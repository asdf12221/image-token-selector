"""Qwen VSI comparison using the released Cambrian-S frame selection.

Keeps Qwen's native processor/chat template and the common benchmark runner.
The override and upstream sampler are separately fingerprinted; existing results
without this receipt must be archived before starting this entry point.
"""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.models import Qwen as NativeQwen
from scripts.run_official_evaluation import atomic_json
SAMPLER=ROOT/'third_party/cambrian-s/lmms-eval/lmms_eval/models/simple/cambrians.py'


def released_sampler():
    import numpy as np
    from decord import VideoReader,cpu
    tree=ast.parse(SAMPLER.read_text())
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='process_video_with_decord']
    namespace={'np':np,'VideoReader':VideoReader,'cpu':cpu}
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(SAMPLER),'exec'),namespace)
    return namespace['process_video_with_decord']


class MatchedQwen(NativeQwen):
    def __init__(self):
        super().__init__()
        self._sample_official=released_sampler()
        self._prepared_video=None
        self._sampling_info=None
        original=self.process_vision_info
        def matched_vision(messages,**kwargs):
            from PIL import Image
            import numpy as np
            from decord import VideoReader,cpu
            transformed=copy.deepcopy(messages)
            video_parts=[p for m in transformed for p in m.get('content',[]) if isinstance(p,dict) and p.get('type')=='video']
            if len(video_parts)!=1: raise ValueError('Matched VSI requires exactly one video')
            part=video_parts[0];path=part['video']
            if self._prepared_video is not None and self._prepared_video[0]==path:
                return self._prepared_video[1]
            vr=VideoReader(path,ctx=cpu(0),num_threads=1)
            total=len(vr);fps=float(vr.get_avg_fps());step=round(fps)
            indices=list(range(0,total,step))
            if len(indices)>128:indices=np.linspace(0,total-1,128,dtype=int).tolist()
            del vr
            frames,_,_,count=self._sample_official(path,SimpleNamespace(video_fps=1,video_max_frames=128,video_force_sample=False),num_threads=1)
            if len(indices)!=count:raise RuntimeError('Official sampler frame count mismatch')
            part['video']=[Image.fromarray(frame,mode='RGB') for frame in frames]
            part.pop('nframes',None)
            part['sample_fps']=count/(total/fps)
            part['raw_fps']=fps
            result=original(transformed,**kwargs)
            imgs,videos,video_kwargs=result
            for tensor,meta in videos:
                # Qwen pads an odd number of frames to its temporal patch size.
                padded=indices+[indices[-1]]*(int(tensor.shape[0])-len(indices))
                meta.update(fps=fps,frames_indices=padded,total_num_frames=total)
            self._sampling_info={'sampler':'cambrian_s_released_1fps_max128','original_fps':fps,
                                 'original_total_frames':total,'selected_frame_indices':indices,
                                 'selected_frame_count':count,'processor_frame_count':int(videos[0][0].shape[0])}
            self._prepared_video=(path,result)
            return result
        self.process_vision_info=matched_vision
        self.metadata.update(video_fps=1,video_force_sample=False,
                             video_sampling='cambrian_s_released_1fps_max128',
                             sampler_sha256=hashlib.sha256(SAMPLER.read_bytes()).hexdigest(),
                             matched_adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                             temporal_padding='repeat_last_frame_if_required_by_native_processor',
                             video_min_pixels=65536,video_max_pixels=131072,last_video_preprocessing_cache=True)

    def generate(self,spec,budget):
        prediction,info=super().generate(spec,budget)
        info['video_sampling']=self._sampling_info
        return prediction,info


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--model',required=True);p.add_argument('--task',required=True);p.add_argument('--output',type=Path,required=True)
    args,_=p.parse_known_args()
    if args.model!='qwen3_5' or args.task!='vsibench':raise SystemExit('This adapter is exclusively for Qwen VSI-Bench')
    args.output.mkdir(parents=True,exist_ok=True)
    receipt={'protocol':'matched-official-vsi-frames-v1','upstream_sampler_sha256':hashlib.sha256(SAMPLER.read_bytes()).hexdigest(),
             'adapter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'benchmark_runner_sha256':hashlib.sha256((ROOT/'scripts/run_official_evaluation.py').read_bytes()).hexdigest(),
             'selected_content':'same source video frame indices as released Cambrian-S, at 1 fps capped at 128',
             'native_processor':'Qwen; duplicate last frame only when required for temporal patches',
             'enable_thinking':False,'video_min_pixels':65536,'video_max_pixels':131072}
    path=args.output/'adapter_override.json'
    if path.exists():
        if json.loads(path.read_text())!=receipt:raise RuntimeError('Matched adapter configuration mismatch')
    elif (args.output/'predictions.jsonl').exists():
        raise RuntimeError('Archive prior video sampling results before matched evaluation')
    else:atomic_json(path,receipt)
    import evaluation.models as models
    models.Qwen=MatchedQwen
    from scripts.run_official_evaluation import main as run
    run()


if __name__=='__main__':main()

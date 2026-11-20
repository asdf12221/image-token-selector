"""Run the unchanged BLINK comparison with a two-GPU model placement."""
import json
import os
from unittest.mock import patch

import run_new_pre_ig_option_reorder as ev


class Runtime:
    def __init__(self):
        import torch
        import evaluation.models as models
        from evaluation.visual_ig import checkpoint_decoder_for_attribution
        from transformers import Qwen3_5ForConditionalGeneration
        from transformers.modeling_outputs import BaseModelOutputWithPooling
        os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
        torch.set_num_threads(3)
        assert torch.cuda.device_count()==2
        models.ROOT=ev.RESOURCE
        lm='model.language_model'
        mapping={'model.visual':0,f'{lm}.embed_tokens':0,f'{lm}.rotary_emb':0,f'{lm}.norm':0,
                 'lm_head':0,**{f'{lm}.layers.{n}':(0 if n<12 else 1) for n in range(32)}}
        pretrained=Qwen3_5ForConditionalGeneration.from_pretrained
        def load(*args,**kw):
            kw.pop('max_memory',None)
            return pretrained(*args,**dict(kw,device_map=mapping))
        with patch.object(Qwen3_5ForConditionalGeneration,'from_pretrained',new=load):
            self.adapter=models.Qwen()
        self.model=self.adapter.model.requires_grad_(False)
        assert self.model.hf_device_map==mapping
        assert {t.device.index for t in self.model.parameters() if t.is_cuda}=={0,1}
        assert all(t.is_cuda for t in self.model.parameters())
        checkpoint_decoder_for_attribution(self.model)
        self.torch,self.payload=torch,BaseModelOutputWithPooling
        past=ev.read(ev.common.base.HISTORY/'environment_0.json')
        actual=json.loads(json.dumps(self.adapter.metadata))
        assert {k:v for k,v in actual.items() if k!='device_map'}=={k:v for k,v in past.items() if k!='device_map'}


if __name__=='__main__':
    ev.common.Runtime=Runtime
    assert not any((ev.OUT/'rows'/'blink').glob('*.json')), 'Do not mix placements'
    ev.write(ev.OUT/'runtime-blink-two-gpu.json',dict(physical_gpus=[2,1],uuids=os.environ['CUDA_VISIBLE_DEVICES'],
        source_sha256=ev.sha(ev.ROOT/'scripts/resume_new_blink_two_gpu.py')))
    ev.run('blink')

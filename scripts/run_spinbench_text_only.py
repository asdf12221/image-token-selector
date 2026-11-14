"""Evaluate SpinBench without image inputs, keeping the benchmark text and scoring."""
import hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/spinbench-text-only-20261112'

def write(path,obj):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');temp.replace(path)

def main():
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
    import torch
    from evaluation.models import Qwen
    from evaluation.protocols import load_rows, sample, score
    torch.set_num_threads(4); rows=load_rows('spinbench');OUT.mkdir(parents=True,exist_ok=True)
    src=[Path(__file__).resolve(),ROOT/'evaluation/models.py',ROOT/'evaluation/protocols.py',ROOT/'datasets/SpinBench/test.jsonl']
    baseline_path=ROOT/'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl';src.append(baseline_path)
    config=dict(protocol='spinbench-text-only-v1',expected=len(rows),model='Qwen3.5-9B',method='original SpinBench problem text with every <image> marker removed; no image parts, no image tokens or vision inputs; all other text and native chat template retained',budget=128,enable_thinking=False,do_sample=False,source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in src})
    cp=OUT/'config.json'
    if cp.exists():assert json.loads(cp.read_text())==config,'resume configuration mismatch'
    else:write(cp,config)
    baseline={r['row_index']:r for r in map(json.loads,baseline_path.read_text().splitlines())};assert len(baseline)==len(rows)
    predpath=OUT/'predictions.jsonl';records=[json.loads(s) for s in predpath.read_text().splitlines()] if predpath.exists() else []
    done={r['row_index']:r for r in records};assert len(done)==len(records) and set(done)<=set(range(len(rows)))
    adapter=Qwen();write(OUT/'model_config.json',adapter.metadata)
    def progress(status):
        ids=sorted(done); correct=sum(bool(done[i]['score']['correct']) for i in ids);base=sum(bool(baseline[i]['score']['correct']) for i in ids)
        gained=sum(not baseline[i]['score']['correct'] and done[i]['score']['correct'] for i in ids);lost=sum(baseline[i]['score']['correct'] and not done[i]['score']['correct'] for i in ids)
        write(OUT/'summary.json',dict(status=status,updated_at=time.strftime('%F %T'),completed=len(ids),expected=len(rows),correct=correct,accuracy=correct/len(ids) if ids else None,paired_baseline_correct=base,paired_baseline_accuracy=base/len(ids) if ids else None,gained=gained,lost=lost,partial_not_final=len(ids)!=len(rows)))
    progress('running')
    with predpath.open('a',buffering=1) as handle:
        for i,row in enumerate(rows):
            if i in done:continue
            original=sample('spinbench',row);parts=[x['text'] for x in original['content'] if x['type']=='text']
            prompt=''.join(parts);assert prompt==row['problem'].replace('<image>','')
            spec=dict(system=original.get('system'),content=[dict(type='text',text=prompt)])
            if i < 4:
                msgs=[{'role':'user','content':spec['content']}]
                rendered=adapter.processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
                assert '<|vision_start|>' not in rendered and '<|image_pad|>' not in rendered and '<image>' not in rendered
            start=time.monotonic();prediction,info=adapter.generate(spec,128)
            r=dict(row_index=i,prediction=prediction,score=score('spinbench',row,prediction),generation=info,seconds=time.monotonic()-start,removed_images=len(original['content'])-len(parts))
            handle.write(json.dumps(r,ensure_ascii=False)+'\n');handle.flush();os.fsync(handle.fileno());done[i]=r
            print(f'row={i} correct={r["score"]["correct"]} time={r["seconds"]:.1f} prediction={prediction[:100]!r}',flush=True)
            if len(done)%10==0:progress('running')
    progress('complete')
if __name__=='__main__':main()

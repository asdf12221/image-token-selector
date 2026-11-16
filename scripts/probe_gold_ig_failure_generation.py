"""Fixed residual-failure probe: extend generation, preserving original prompt/mask."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/gold-ig-failure-analysis-20261116/long-generation'

def read(path):return json.loads(path.read_text())
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)

def plan():
    rows=read(OUT.parent/'rows.json')
    hard=[r for r in rows if r['budget_exhausted'] and not r['positive_correct']]
    disagreement=[r for r in hard if r['candidate_correct']]
    order=lambda r:hashlib.sha256(f"gold-failure-long-20261116-{r['row_index']}".encode()).hexdigest()
    rest=sorted([r for r in hard if not r['candidate_correct']],key=order)[:11]
    controls=sorted([r for r in rows if r['budget_exhausted'] and r['positive_correct']],key=order)[:8]
    return sorted([dict(row_index=r['row_index'],stratum='candidate_right_failure' if r in disagreement else 'other_failure' if not r['positive_correct'] else 'historically_scored_correct_control') for r in disagreement+rest+controls],key=lambda r:r['row_index'])

def run(args):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu),TOKENIZERS_PARALLELISM='false',SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0')
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    import evaluation.models as models
    import evaluation.protocols as protocols
    from scripts.run_visual_ig_ablation import prepare
    from scripts.analyze_gold_ig_failures import explicit_answer
    resource=Path('/home/jingyue/icml2027');models.ROOT=protocols.ROOT=resource
    torch.set_num_threads(3)
    selected=plan();OUT.mkdir(parents=True,exist_ok=True)
    config=dict(selected=selected,budget=768,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        policy='All 13 candidate-right generation failures, 11 hash-selected remaining truncated failures and 8 hash-selected truncated correct controls. Original prompt and exact Gold-positive mask. No changes to official scoring. Not a population estimate.')
    dest=OUT/'manifest.json'
    if dest.exists():assert read(dest)==config
    else:write(dest,config)
    adapter=models.Qwen();model=adapter.model;model.requires_grad_(False)
    write(OUT/f'environment-shard{args.shard_index}.json',adapter.metadata)
    dataset=protocols.load_rows('spinbench')
    todo=selected[args.shard_index::args.shard_count]
    for k,item in enumerate(todo):
        i=item['row_index'];dest=OUT/f'rows/{i:05d}.json'
        if dest.exists():continue
        start=time.monotonic();row=dataset[i]
        history=read(ROOT/f'results/gold-ig-positive-spinbench-20261115/rows/{i:05d}.json')['conditions']['main']
        inputs=prepare(adapter,protocols.sample('spinbench',row))
        cache=torch.load(ROOT/f'results/object-region-spinbench-20261103/rows/{i:05d}/tokens.pt',map_location='cpu',weights_only=True)
        assert inputs.image_grid_thw.tolist()==[r['image_grid_thw'] for r in cache]
        features=[r['original_features'].to(adapter.device) for r in cache]
        points=[]
        for x,ret in zip(features,history['retention']):
            z=x.float().mean(0,keepdim=True).to(x.dtype).expand_as(x).clone()
            z[ret['kept_indices']]=x[ret['kept_indices']];points.append(z)
        feed={k:v for k,v in inputs.items() if k!='pixel_values'}
        feed['mm_encoder_outputs']={'image':BaseModelOutputWithPooling(pooler_output=tuple(points))}
        model.model.rope_deltas=None
        with torch.inference_mode():out=model.generate(**feed,max_new_tokens=768,do_sample=False,use_cache=True)
        ids=out[0,inputs.input_ids.shape[1]:].cpu().tolist()
        old=history['generated_token_ids'];prefix=ids[:len(old)]==old
        assert prefix,('128-token prefix mismatch',i)
        text=adapter.processor.tokenizer.decode(ids,skip_special_tokens=True).strip()
        answer=explicit_answer(text)
        result=dict(**item,prediction=text,generated_token_ids=ids,generated_tokens=len(ids),budget_exhausted=len(ids)==768,
            original_128_prefix_exact=prefix,score=protocols.score('spinbench',row,text),explicit_answer=answer,
            explicit_answer_correct=answer==row['answer'] if answer else None,gold=row['answer'],
            previous_score=history['score'],seconds=time.monotonic()-start)
        write(dest,result)
        print(f"shard={args.shard_index} {k+1}/{len(todo)} row={i} tokens={len(ids)} official={result['score']['correct']} explicit={answer} gold={row['answer']}",flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--shard-count',type=int,default=1)
    run(p.parse_args())

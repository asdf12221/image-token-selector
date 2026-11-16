"""Teacher-forced counterfactuals on all 45 Gold-positive regressions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/gold-ig-failure-analysis-20261116/restoration'

def read(p):return json.loads(p.read_text())
def write(p,r):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)

def main(args):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu),TOKENIZERS_PARALLELISM='false',SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0')
    import numpy as np
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    import evaluation.models as models
    import evaluation.protocols as protocols
    from scripts.run_visual_ig_ablation import prepare,option_letters
    from scripts.analyze_candidate_ig_structure import candidate_scores
    resource=Path('/home/jingyue/icml2027');models.ROOT=protocols.ROOT=resource;torch.set_num_threads(3)
    selected=[r['row_index'] for r in read(OUT.parent/'rows.json') if r['group']=='lost']
    config=dict(indices=selected,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        conditions=['positive','restore_025','restore_050','restore_075','full','margin_positive','margin_matched_count'],
        policy='Post-hoc diagnosis of all 45 regressions, not held-out method evaluation. Restoration interpolates removed features toward original features; retained features fixed. Margin IG subtracts original highest-wrong candidate IG from gold IG. Teacher-forced candidate ranking only, not free generation.')
    p=OUT/'manifest.json'
    if p.exists():assert read(p)==config
    else:write(p,config)
    adapter=models.Qwen();model=adapter.model;model.requires_grad_(False);write(OUT/'environment.json',adapter.metadata)
    data=protocols.load_rows('spinbench')
    for count,i in enumerate(selected):
        p=OUT/f'rows/{i:05d}.json'
        if p.exists():continue
        start=time.monotonic();row=data[i];gold=row['answer'];letters=option_letters(row['problem']);g=letters.index(gold)
        history=read(ROOT/f'results/gold-ig-positive-spinbench-20261115/rows/{i:05d}.json')
        original=history['original_measure'];wrong=max((c for c in letters if c!=gold),key=lambda c:original['option_logits'][letters.index(c)])
        _,vectors=candidate_scores(i,letters,dict(zip(letters,original['option_probabilities'])),return_candidates=True)
        inputs=prepare(adapter,protocols.sample('spinbench',row))
        saved=torch.load(ROOT/f'results/object-region-spinbench-20261103/rows/{i:05d}/tokens.pt',map_location='cpu',weights_only=True)
        assert inputs.image_grid_thw.tolist()==[r['image_grid_thw'] for r in saved]
        x=[r['original_features'].to(adapter.device) for r in saved]
        mu=[z.float().mean(0,keepdim=True).to(z.dtype) for z in x]
        feed={k:v for k,v in inputs.items() if k!='pixel_values'}
        with torch.inference_mode():feed['position_ids'],_=model.model.get_rope_index(input_ids=inputs.input_ids,mm_token_type_ids=inputs.mm_token_type_ids,image_grid_thw=inputs.image_grid_thw,attention_mask=inputs.attention_mask)
        ids=[adapter.processor.tokenizer.encode(c,add_special_tokens=False)[0] for c in letters]
        def measure(points):
            model.model.rope_deltas=None
            with torch.inference_mode():z=model(**feed,mm_encoder_outputs={'image':BaseModelOutputWithPooling(pooler_output=tuple(points))},use_cache=False,logits_to_keep=1,return_dict=True).logits[0,-1,ids].float()
            return dict(logits=z.cpu().tolist(),candidate_prediction=letters[int(z.argmax())],candidate_correct=letters[int(z.argmax())]==gold,
                gold_probability=float(z.softmax(-1)[g]),margin=float(z[g]-torch.cat([z[:g],z[g+1:]]).max()))
        result={}
        for name,alpha in [('positive',0),('restore_025',.25),('restore_050',.5),('restore_075',.75),('full',1)]:
            points=[]
            for a,m,ret in zip(x,mu,history['conditions']['main']['retention']):
                z=(m.float()+alpha*(a.float()-m.float())).to(a.dtype);z[ret['kept_indices']]=a[ret['kept_indices']];points.append(z)
            result[name]=measure(points)
        for name in ['margin_positive','margin_matched_count']:
            points=[]
            for j,(a,m,ret) in enumerate(zip(x,mu,history['conditions']['main']['retention'])):
                score=np.array(vectors[gold][j])-np.array(vectors[wrong][j])
                keep=np.flatnonzero(score>0) if name=='margin_positive' else np.argsort(-score,kind='stable')[:ret['retained']]
                z=m.expand_as(a).clone();z[keep.tolist()]=a[keep.tolist()];points.append(z)
            result[name]=measure(points)
        for name,old in [('positive',history['conditions']['main']['measure']),('full',history['original_measure'])]:
            error=max(abs(a-b) for a,b in zip(result[name]['logits'],old['option_logits']));assert error<=.25,(i,name,error)
        write(p,dict(row_index=i,gold=gold,fixed_wrong=wrong,conditions=result,seconds=time.monotonic()-start))
        print(f"{count+1}/{len(selected)} row={i} "+' '.join(f'{k}:{int(v["candidate_correct"])}' for k,v in result.items()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);main(p.parse_args())

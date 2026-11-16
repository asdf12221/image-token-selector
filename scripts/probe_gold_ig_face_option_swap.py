"""Diagnose option-order sensitivity while keeping images and Gold-positive masks fixed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/gold-ig-failure-analysis-20261116/face-option-swap'
def read(p):return json.loads(p.read_text())
def write(p,r):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)

def main(args):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu),TOKENIZERS_PARALLELISM='false',SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0')
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    import evaluation.models as models
    import evaluation.protocols as protocols
    from scripts.run_visual_ig_ablation import prepare
    resource=Path('/home/jingyue/icml2027');models.ROOT=protocols.ROOT=resource;torch.set_num_threads(3)
    rr=[r for r in read(OUT.parent/'rows.json') if r['task']=='face_rotation_classification_own_perspective']
    config=dict(indices=[r['row_index'] for r in rr],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        policy='Post-hoc all 94 own-perspective face questions. Swap textual A/B option meanings only; images unchanged. Gold-positive masks remain the original-prompt masks; IG not recomputed. Teacher-forced candidate argmax only.')
    p=OUT/'manifest.json'
    if p.exists():assert read(p)==config
    else:write(p,config)
    adapter=models.Qwen();model=adapter.model;model.requires_grad_(False);write(OUT/'environment.json',adapter.metadata)
    data=protocols.load_rows('spinbench');ids=[adapter.processor.tokenizer.encode(c,add_special_tokens=False)[0] for c in ['A','B']]
    for k,meta in enumerate(rr):
        i=meta['row_index'];p=OUT/f'rows/{i:05d}.json'
        if p.exists():continue
        row=dict(data[i]);old=row['problem'];choices=row['metadata']['choices']
        assert choices in ['A. right, B. left','A. left, B. right'] and choices in old
        other='A. left, B. right' if choices=='A. right, B. left' else 'A. right, B. left'
        row['problem']=old.replace(choices,other);swapped_gold='B' if row['answer']=='A' else 'A'
        inputs=prepare(adapter,protocols.sample('spinbench',row))
        hist=read(ROOT/f'results/gold-ig-positive-spinbench-20261115/rows/{i:05d}.json')
        saved=torch.load(ROOT/f'results/object-region-spinbench-20261103/rows/{i:05d}/tokens.pt',map_location='cpu',weights_only=True)
        assert inputs.image_grid_thw.tolist()==[r['image_grid_thw'] for r in saved]
        features=[r['original_features'].to(adapter.device) for r in saved];masked=[]
        for x,ret in zip(features,hist['conditions']['main']['retention']):
            z=x.float().mean(0,keepdim=True).to(x.dtype).expand_as(x).clone();z[ret['kept_indices']]=x[ret['kept_indices']];masked.append(z)
        feed={k:v for k,v in inputs.items() if k!='pixel_values'}
        with torch.inference_mode():feed['position_ids'],_=model.model.get_rope_index(input_ids=inputs.input_ids,mm_token_type_ids=inputs.mm_token_type_ids,image_grid_thw=inputs.image_grid_thw,attention_mask=inputs.attention_mask)
        result={}
        for name,points,original_measure in [('full',features,hist['original_measure']),('positive',masked,hist['conditions']['main']['measure'])]:
            model.model.rope_deltas=None
            with torch.inference_mode():z=model(**feed,mm_encoder_outputs={'image':BaseModelOutputWithPooling(pooler_output=tuple(points))},use_cache=False,logits_to_keep=1,return_dict=True).logits[0,-1,ids].float()
            prediction=['A','B'][int(z.argmax())]
            result[name]=dict(logits=z.cpu().tolist(),prediction=prediction,correct=prediction==swapped_gold,
                original_prediction=original_measure['candidate_prediction'],original_correct=original_measure['candidate_correct'],
                letter_unchanged=prediction==original_measure['candidate_prediction'],semantic_choice_unchanged=prediction!=original_measure['candidate_prediction'])
        write(p,dict(row_index=i,gold=row['answer'],swapped_gold=swapped_gold,old_choices=choices,new_choices=other,conditions=result))
        if (k+1)%10==0:print(f'{k+1}/{len(rr)}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);main(p.parse_args())

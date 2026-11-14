"""VLI-style attention visualisation on Qwen3.5-9B and SpinBench.

This is a transfer experiment, not an author-code reproduction: Qwen3.5 has
eight full-attention layers and the calibration regions are existing automatic
SpinBench object masks, not MC-Bench human-grounded object annotations.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = ROOT/'datasets/SpinBench/test.jsonl'
REGIONS = ROOT/'results/object-region-spinbench-20261103/rows'
OUT = ROOT/'results/vli-attention-spinbench-qwen35-20261110'
SEED = 20261110
LAYERS = (3,7,11,15,19,23,27,31)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def make_plan(rows):
    unique, seen_image = {}, set()
    for index, row in enumerate(rows):
        meta = row.get('metadata', {})
        if meta.get('task_type') != 'infinigen_spatial_relation_grounding_left_right':
            continue
        path = REGIONS/f'{index:05d}'/'mapping.json'
        if not path.is_file(): continue
        mapping = json.loads(path.read_text())
        if not mapping.get('confirmed') or len(mapping.get('images',[])) != 1: continue
        image = mapping['images'][0]
        if not image.get('kept_indices'): continue
        scene = str(meta['index']).split('_')[0]
        if scene in unique or row['images'][0] in seen_image: continue
        seen_image.add(row['images'][0])
        unique[scene] = dict(row_index=index, scene=scene, image=row['images'][0],
                             region_indices=image['kept_indices'], tokens=image['tokens'],
                             grid=image['merged_grid_hw'], mapping_sha256=sha(path))
    choices = sorted(unique.values(), key=lambda x:x['scene'])
    random.Random(SEED).shuffle(choices)
    if len(choices) < 40: raise RuntimeError('Not enough independent images with existing region masks')
    return [dict(x, split='calibration' if i < 32 else 'evaluation') for i,x in enumerate(choices[:40])]


def run(args):
    os.environ.update(TOKENIZERS_PARALLELISM='false', SHUFFLE_LLM_INPUT_TOKENS='0',
                      SHUFFLE_IMAGE_PATCH_TOKENS='0')
    import torch
    import torch.nn.functional as F
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv
    from evaluation.models import Qwen
    from evaluation.protocols import load_rows, sample
    from scripts.run_visual_ig_ablation import prepare, option_letters

    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(4)
    rows = load_rows('spinbench')
    plan = make_plan(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(paper='Liu et al., ACL 2026, doi:10.18653/v1/2026.acl-long.1784',
        model='Qwen3.5-9B', dataset='SpinBench', selection='left-right grounding',
        split='32 calibration / 8 evaluation images, unique source scene and image; seed 20261110',
        target='last prompt position, predicts first answer token; no teacher-forced answer',
        attention='actual last-query full-attention weights, all keys softmax; image-token slice',
        figure3='per-head maximum over image keys; per-sample plus held-out sample mean; figure caption does not specify all pooling details',
        scoring='mean raw attention mass inside existing automatically localized object-region union on calibration set',
        caution='Region labels are model-localized, not MC-Bench ground truth; no expert calibration to conflict-token-specific objects.',
        full_attention_layers=list(LAYERS), linear_attention_layers='not available as softmax attention heads',
        expert_heads=[8,64], mask_energy=0.4,
        ungrounded='image token features replaced by zero, retaining token positions and prompt; one operationalization of null tokens',
        dataset_sha256=sha(SOURCE), script_sha256=sha(Path(__file__).resolve()), plan=plan)
    manifest_path=args.output/'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError('Manifest mismatch: use a new output directory')
    if not manifest_path.exists(): write(manifest_path,manifest)
    adapter=Qwen(); model=adapter.model
    model.requires_grad_(False)
    if tuple(i for i,l in enumerate(model.model.language_model.layers) if hasattr(l,'self_attn')) != LAYERS:
        raise RuntimeError('Unexpected full-attention layout')
    heads=model.config.text_config.num_attention_heads
    if heads != 16: raise RuntimeError('Unexpected attention-head count')
    captured={}; collecting={'enabled':False, 'visual_ids':None, 'verify':False}

    def hook(layer):
        def extract(module, positional, kwargs):
            if not collecting['enabled']: return
            x=kwargs['hidden_states']; b,seq,_=x.shape
            assert b==1 and seq>1 and kwargs.get('past_key_values') is None
            dim=module.head_dim
            q,_=torch.chunk(module.q_proj(x).view(b,seq,-1,dim*2),2,dim=-1)
            q=module.q_norm(q.reshape(b,seq,-1,dim)).transpose(1,2)
            k=module.k_norm(module.k_proj(x).reshape(b,seq,-1,dim)).transpose(1,2)
            cos,sin=kwargs['position_embeddings']
            q,k=apply_rotary_pos_emb(q,k,cos,sin)
            k=repeat_kv(k,module.num_key_value_groups)
            qlast=q[:,:,-1:,:]
            weights=torch.softmax(torch.matmul(qlast.float(),k.float().transpose(-1,-2))*module.scaling,dim=-1)
            assert torch.allclose(weights.sum(-1),torch.ones_like(weights.sum(-1)),atol=1e-5)
            visual=weights[0,:,0,collecting['visual_ids']]
            item={'visual':visual.float().cpu().tolist(), 'visual_mass':visual.sum(-1).float().cpu().tolist()}
            if collecting['verify']:
                v=module.v_proj(x).reshape(b,seq,-1,dim).transpose(1,2)
                v=repeat_kv(v,module.num_key_value_groups)
                expected=F.scaled_dot_product_attention(qlast,k,v,dropout_p=0.0,is_causal=False)
                actual=torch.matmul(weights,v.float())
                err=(expected.float()-actual.float()).abs()
                scale_max=expected.float().abs().max().clamp_min(1e-6)
                scale_mean=expected.float().abs().mean().clamp_min(1e-6)
                item['validation']={'max_abs':float(err.max()),'mean_abs':float(err.mean()),
                    'max_error_over_max_reference':float(err.max()/scale_max),
                    'mean_error_over_mean_reference':float(err.mean()/scale_mean)}
                if float(err.max()/scale_max)>0.03 or float(err.mean()/scale_mean)>0.02:
                    raise RuntimeError(f'attention reconstruction failed layer {layer}: {item["validation"]}')
            captured[layer]=item
        return extract

    hooks=[model.model.language_model.layers[i].self_attn.register_forward_pre_hook(hook(i),with_kwargs=True) for i in LAYERS]
    try:
        for count,item in enumerate(plan):
            i=item['row_index']; out=args.output/'rows'/f'{i:05d}.json'
            if out.exists(): print('reused',i,flush=True);continue
            inputs=prepare(adapter,sample('spinbench',rows[i]))
            assert inputs.input_ids.shape[0]==1 and bool(torch.all(inputs.attention_mask==1))
            ids=(inputs.input_ids[0]==model.config.image_token_id).nonzero().flatten()
            if len(ids)!=item['tokens']:raise RuntimeError(f'image token mismatch for row {i}')
            assert inputs.image_grid_thw.shape[0]==1
            gh,gw=map(int,inputs.image_grid_thw[0,1:].tolist())
            if [gh//2,gw//2] != item['grid']: raise RuntimeError('visual grid changed')
            with torch.no_grad():
                encoded=model.model.get_image_features(inputs.pixel_values,inputs.image_grid_thw,return_dict=True)
                features=tuple(x.detach() for x in encoded.pooler_output)
                feed={k:v for k,v in inputs.items() if k!='pixel_values'}
                feed['position_ids'],_=model.model.get_rope_index(input_ids=inputs.input_ids,
                    mm_token_type_ids=inputs.mm_token_type_ids,image_grid_thw=inputs.image_grid_thw,
                    attention_mask=inputs.attention_mask)
                collecting.update(enabled=True,visual_ids=ids,verify=(count==0));captured.clear()
                grounded=model(**feed,mm_encoder_outputs={'image':BaseModelOutputWithPooling(pooler_output=features)},
                               use_cache=False,logits_to_keep=1,return_dict=True).logits[0,-1].float()
                collecting['enabled']=False
                assert set(captured)==set(LAYERS)
                null=tuple(torch.zeros_like(x) for x in features)
                ungrounded=model(**feed,mm_encoder_outputs={'image':BaseModelOutputWithPooling(pooler_output=null)},
                                 use_cache=False,logits_to_keep=1,return_dict=True).logits[0,-1].float()
                pg=torch.softmax(grounded,dim=-1);pu=torch.softmax(ungrounded,dim=-1);m=(pg+pu)/2
                js=.5*((pg*(pg.clamp_min(1e-30).log()-m.clamp_min(1e-30).log())).sum()+
                        (pu*(pu.clamp_min(1e-30).log()-m.clamp_min(1e-30).log())).sum())
                suspicious=int((torch.log_softmax(grounded,dim=-1)-torch.log_softmax(ungrounded,dim=-1)).argmax())
                letters=option_letters(rows[i]['problem']); token_ids=[adapter.processor.tokenizer.encode(a,add_special_tokens=False) for a in letters]
                assert all(len(x)==1 for x in token_ids)
                logits={a:float(grounded[x[0]]) for a,x in zip(letters,token_ids)}
                pred=max(letters,key=lambda a:logits[a])
            result={'row_index':i,'split':item['split'],'image':item['image'],'scene':item['scene'],
                    'question':rows[i]['problem'],'answer':rows[i]['answer'],'prediction':pred,
                    'option_logits':logits,'grounded_ungrounded_js_nats':float(js),
                    'suspicious_token_id':suspicious,
                    'suspicious_token_text':adapter.processor.tokenizer.decode([suspicious]),
                    'region_indices':item['region_indices'],'grid':item['grid'],
                    'layers':{str(k):v for k,v in captured.items()}}
            write(out,result)
            print(f"[{count+1}/{len(plan)}] row={i} split={item['split']} pred={pred} gold={rows[i]['answer']} JS={float(js):.4f}",flush=True)
            del inputs,features,encoded,feed,grounded,ungrounded,pg,pu,m
    finally:
        for h in hooks:h.remove()
    print('capture complete',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUT)
    args=p.parse_args();run(args)


if __name__=='__main__':main()

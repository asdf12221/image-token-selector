"""Remove low-ranked post-vision token positions before the hybrid language model."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_visual_ig_ablation import prepare
CACHE=ROOT/'results/visual-ig-spinbench-50steps-20261102/attributions'
PCTS=(10,25,50,75,90)

def select_positions(counts,scores,percent):
    assert len(counts)==len(scores)
    result=[];offset=0
    for count,values in zip(counts,scores):
        assert len(values)==count
        result.extend(offset+i for i in sorted(range(count),key=lambda i:(-values[i],i))[:count*percent//100])
        offset+=count
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int,default=2739);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
    import torch
    from evaluation.models import Qwen
    from evaluation.protocols import load_rows,sample,score
    torch.set_num_threads(4);rows=load_rows('spinbench');assert 0<=a.start<a.end<=len(rows)
    a.output.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),ROOT/'evaluation/models.py',ROOT/'evaluation/protocols.py',ROOT/'scripts/run_visual_ig_ablation.py',ROOT/'datasets/SpinBench/test.jsonl']
    config=dict(protocol='post-vision-sequence-removal-original-mrope-v1',start=a.start,end=a.end,smoke=a.smoke,seed=20261101,keep_percentages=list(PCTS),targets=['model','gold','random'],budget=128,
        intervention='remove unselected image embeddings from decoder input after vision encoder; preserve original multimodal positions of retained tokens; generated positions follow original uncompressed prompt',
        distinction='true sequence removal in both full and linear attention, not attention mask, mean replacement, or removal before vision encoding; linear convolution adjacency changes',
        sha256={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths})
    c=a.output/'config.json'
    if c.exists():assert json.loads(c.read_text())==config
    else:c.write_text(json.dumps(config,indent=2,ensure_ascii=False)+'\n')
    adapter=Qwen();model=adapter.model;model.requires_grad_(False)
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos]);assert None not in eos
    for index in range(a.start,a.end):
        dest=a.output/'rows'/f'{index:05d}.json';dest.parent.mkdir(exist_ok=True)
        if dest.exists():continue
        start=time.monotonic();spec=sample('spinbench',rows[index]);inputs=prepare(adapter,spec)
        length=inputs.input_ids.shape[-1];assert inputs.input_ids.shape[0]==1 and bool(inputs.attention_mask.all())
        with torch.inference_mode():
            features=tuple(x.detach() for x in model.model.get_image_features(inputs.pixel_values,inputs.image_grid_thw,return_dict=True).pooler_output)
            embeds=model.get_input_embeddings()(inputs.input_ids).clone()
            visual=torch.nonzero(inputs.input_ids[0]==model.config.image_token_id).flatten()
            assert len(visual)==sum(len(x) for x in features)
            embeds[0,visual]=torch.cat(features,dim=0).to(embeds.dtype)
            positions,delta=model.model.get_rope_index(input_ids=inputs.input_ids,mm_token_type_ids=inputs.mm_token_type_ids,image_grid_thw=inputs.image_grid_thw,attention_mask=inputs.attention_mask)
        assert positions.shape[-1]==length and visual[-1]<length-1
        counts=[len(x) for x in features]; attrs={}; attribution_sha256={}
        for target in ('model','gold'):
            path=CACHE/target/f'{index:05d}.json';v=json.loads(path.read_text());assert v['row_index']==index and v['tokens_per_image']==counts and v['steps']==50
            attrs[target]=v['scores'];attribution_sha256[target]=hashlib.sha256(path.read_bytes()).hexdigest()
        gen=torch.Generator(device='cpu').manual_seed(20261101+index)
        random_scores=[]
        for n in counts:
            perm=torch.randperm(n,generator=gen);rank=torch.empty(n);rank[perm]=torch.arange(n,dtype=torch.float32);random_scores.append((-rank).tolist())
        def generate(selected):
            keep=torch.ones(length,dtype=torch.bool,device=embeds.device);keep[visual]=False
            if selected:keep[visual[torch.tensor(selected,device=visual.device)]]=True
            assert bool(keep[-1]); x=embeds[:,keep];pos=positions[:,:,keep]
            with torch.inference_mode():
                out=model.model.language_model(inputs_embeds=x,position_ids=pos,attention_mask=torch.ones((1,x.shape[1]),dtype=torch.long,device=x.device),use_cache=True)
                cache=out.past_key_values;token=int(model.lm_head(out.last_hidden_state[:,-1:,:]).argmax(dim=-1).item());ids=[token]
                while token not in eos and len(ids)<128:
                    step=len(ids)-1; tok=torch.tensor([[token]],device=x.device)
                    pos2=torch.full((3,1,1),length+int(delta.item())+step,device=x.device,dtype=positions.dtype)
                    mask=torch.ones((1,x.shape[1]+len(ids)),device=x.device,dtype=torch.long)
                    out=model.model.language_model(input_ids=tok,position_ids=pos2,attention_mask=mask,past_key_values=cache,use_cache=True)
                    cache=out.past_key_values;token=int(model.lm_head(out.last_hidden_state[:,-1:,:]).argmax(dim=-1).item());ids.append(token)
            pred=adapter.processor.tokenizer.decode(ids,skip_special_tokens=True).strip()
            return dict(prediction=pred,generated_token_ids=ids,score=score('spinbench',rows[index],pred),kept_image_tokens=len(selected),total_image_tokens=len(visual),prompt_tokens_after_removal=int(keep.sum()))
        all_ids=list(range(len(visual)));baseline=generate(all_ids)
        if a.smoke:
            with torch.inference_mode():
                native=model.generate(**inputs,max_new_tokens=128,do_sample=False,use_cache=True)
            expected=native[0,length:].tolist()
            assert baseline['generated_token_ids']==expected,(index,'manual full-retention generation differs',baseline['generated_token_ids'],expected)
            historical=ROOT/'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl'
            with historical.open() as f:
                old=next(json.loads(s) for s in f if json.loads(s)['row_index']==index)
            assert baseline['prediction']==old['prediction'],(index,'historical prediction differs')
        conditions=[]
        for target,values in [('model',attrs['model']),('gold',attrs['gold']),('random',random_scores)]:
            for pct in (PCTS if not a.smoke else (50,)):
                chosen=select_positions(counts,values,pct);result=generate(chosen);result.update(target=target,keep_percent=pct);conditions.append(result)
        rec=dict(row_index=index,baseline=baseline,conditions=conditions,attribution_sha256=attribution_sha256,smoke_native_exact=a.smoke,seconds=time.monotonic()-start)
        tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(rec,ensure_ascii=False)+'\n');tmp.replace(dest)
        print(f'row={index} conditions={len(conditions)} seconds={rec["seconds"]:.1f}',flush=True)

if __name__=='__main__':main()

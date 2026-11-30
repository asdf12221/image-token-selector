from contextlib import nullcontext
from paired_visual_flow import block_low
from paired_answer import read_answer
import argparse, json, random, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from evaluation import protocols as p
from evaluation.visual_ig import activation_offload, checkpoint_decoder_for_attribution, integrated_gradients, top_token_indices
from evaluation.entropy_ig_retention import retain_indices
import run_cross_dataset_pre_ig_option_reorder as cross
import run_more_pre_ig_option_reorder as more
import run_new_pre_ig_option_reorder as blink
from run_pre_ig_option_reorder import reorder, balanced_permutations, explicit_terminal_letter
from run_visual_ig_ablation import write_json
RESOURCE=ROOT.parent.parent
TASKS=('spinbench','cv_bench','embspatial','blink','mmvp','3dsrbench')
def dataset(task):
    if task=='blink':
        import pyarrow.parquet as pq
        return sum(pq.ParquetFile(f).metadata.num_rows for f in blink.files(task)),blink.rows(task)
    rows=more.rows_for(task) if task in more.TASKS else p.load_rows(task)
    return len(rows),rows

def choices(task,row,i):
    options=None
    images=None
    if task=='spinbench':
        _,order,*_=balanced_permutations(row,i)
        new=reorder(row,order)
        letters,gold,images=''.join(new['letters']),row['answer'].strip(),new['image_order']
    elif task=='blink':
        new,order,letters,gold,options=blink.permute(task,row,i)
    elif task in cross.TASKS:
        new,order,letters=cross.permute(task,row,i)
        gold=row['answer'].strip('()') if task=='cv_bench' else chr(65+row['answer'])
        options=new['choices'] if task=='cv_bench' else new['answer_options']
    else:
        new,order,letters=more.permute(task,row,i)
        gold=more.gold_for(task,row)
        options=[new[k] for k in letters] if task=='3dsrbench' else new['Options']
    return new,list(order),letters,gold,images,options

def load(name):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from qwen_vl_utils import process_vision_info
    torch.set_num_threads(3)
    assert torch.cuda.device_count()==1
    path=RESOURCE/'models'/name
    if not (path/'config.json').exists(): path=ROOT/'models'/name
    processor=AutoProcessor.from_pretrained(path,local_files_only=True)
    model=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,
          device_map='cuda:0',disable_mmap=True,attn_implementation='sdpa',local_files_only=True).eval().requires_grad_(False)
    checkpoint_decoder_for_attribution(model)
    def prepare(spec):
        messages=[]
        if spec.get('system'): messages.append(dict(role='system',content=spec['system']))
        messages.append(dict(role='user',content=spec['content']))
        prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        images,videos,kw=process_vision_info(messages,image_patch_size=model.config.vision_config.patch_size,
                       return_video_kwargs=True,return_video_metadata=True)
        assert videos is None
        return processor(text=[prompt],images=images,do_resize=False,return_tensors='pt',**kw).to(model.device)
    return model,processor.tokenizer,prepare

def measure(model,tok,prepare,task,row,i, flow=False, post=False):
    import torch
    new,order,letters,gold,images,options=choices(task,row,i)
    original=prepare(p.sample(task,row))
    moved=prepare(p.sample(task,new))
    target,=tok.encode(gold,add_special_tokens=False)
    grid=original.image_grid_thw
    images=list(range(len(grid))) if images is None else images
    assert grid[images].tolist()==moved.image_grid_thw.tolist()
    counts=grid.prod(-1).tolist()
    pixels=original.pop('pixel_values')
    a=pixels.split(counts)
    b=moved.pop('pixel_values').split([counts[j] for j in images])
    assert all(torch.equal(a[j],v) for j,v in zip(images,b,strict=True))
    with torch.no_grad():
        features=model.model.get_image_features(pixels,grid,return_dict=True)
        full=tuple(features.pooler_output)
        sizes=[len(x) for x in full]
        hidden=features.last_hidden_state
        window=reverse=None
        if model.config.model_type=='qwen2_5_vl':
            from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import get_vision_window_index
            vision=model.model.visual
            window,_=get_vision_window_index(grid,spatial_merge_size=vision.spatial_merge_size,
                window_size=vision.window_size,patch_size=vision.patch_size,kwargs={})
            reverse=window.argsort()
            # Keep patch groups in canonical image order while building the mask.
            hidden=hidden.reshape(len(window),vision.spatial_merge_unit,-1)[reverse].reshape_as(hidden)
        pre=hidden.split(counts)
        deep=getattr(features,'deepstack_features',None)
        feed=dict(original)
        feed['position_ids'],_=model.model.get_rope_index(input_ids=original.input_ids,
            mm_token_type_ids=original.mm_token_type_ids,image_grid_thw=grid,attention_mask=original.attention_mask)

    def project(xs):
        hidden=torch.cat(xs).to(full[0].dtype)
        if window is not None:
            hidden=hidden.reshape(len(window),model.model.visual.spatial_merge_unit,-1)[window].reshape_as(hidden)
        projected=model.model.visual.merger(hidden)
        if reverse is not None:
            projected=projected[reverse]
        return projected.split(sizes)

    def payload(xs,idx):
        output=type(features)(pooler_output=tuple(xs[j] for j in idx))
        if deep is not None:
            output.deepstack_features=[tuple(level[j] for j in idx) for level in deep]
        return {'image':output}

    ig_features = full if post else pre
    def projected(xs):
        return tuple(x.to(full[0].dtype) for x in xs) if post else project(xs)

    def objective(xs):
        out=model(**feed,mm_encoder_outputs=payload(projected(xs),range(len(full))),
                  use_cache=False,logits_to_keep=1,return_dict=True)
        return out.logits[0,-1,target].float()

    with activation_offload():
        scores,_=integrated_gradients(ig_features,objective,steps=1)
    kept=[top_token_indices(s,50).tolist() for s in scores]
    gold_moved=letters[order.index(letters.index(gold))]
    answers={}
    with torch.no_grad():
        assert all(torch.equal(a,b) for a,b in zip(full,project(pre),strict=True))
        replaced = None if flow else retain_indices(ig_features,kept)[0]
        for label,xs in [('full',full),(('flow',full) if flow else (('post_mean' if post else 'mean'),projected(replaced)))]:
            model.model.rope_deltas=None
            n=moved.input_ids.shape[1]
            with (block_low(model,moved,scores,images) if label=='flow' else nullcontext()) as blocked:
                ids=model.generate(**moved,mm_encoder_outputs=payload(xs,images),
                    do_sample=False,use_cache=True,max_new_tokens=256)[0,n:].tolist()
            text=tok.decode(ids,skip_special_tokens=True).strip()
            letter,_=explicit_terminal_letter(text)
            match=letter
            if match is None and options is not None and len(ids)<256:
                normal=blink.norm(text)
                exact=[k for k,v in zip(letters,options,strict=True)
                       if normal in {blink.norm(v),blink.norm(f'{k}. {v}'),blink.norm(f'({k}) {v}'),
                                     blink.norm(f'{k}) {v}')}]
                match=exact[0] if len(exact)==1 else None
            if flow or post:
                match = read_answer(text,len(ids)>=256,letters,options)
            answers[label]=dict(prediction=text,letter=letter,exact_letter=match,
                strict_correct=letter==gold_moved,exact_correct=match==gold_moved,truncated=len(ids)>=256)
    if flow:
        answers['flow']['blocked_indices_per_moved_image'] = blocked
    return dict(row=i,gold=gold,permutation=order,reordered_gold=gold_moved,
                kept_counts=list(map(len,kept)),patches=sizes if post else counts,conditions=answers)

def main():
    import fcntl
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--limit',type=int,default=128)
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args()
    out=a.out/a.model/('smoke' if a.smoke else 'scores')
    out.mkdir(parents=True,exist_ok=True)
    p.ROOT=RESOURCE
    with (out/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        model,tok,prepare=load(a.model)
        for task in TASKS:
            size,rows=dataset(task)
            count=size if task=='mmvp' else min(a.limit,size)
            indices=set(random.Random('pre-ig-multimodel-20261124:'+task).sample(range(size),count))
            if a.smoke: indices={min(indices)}
            done=0
            for i,row in enumerate(rows):
                if i not in indices: continue
                dest=out/task/f'{i:05d}.json'
                if not dest.exists(): write_json(dest,measure(model,tok,prepare,task,row,i))
                done+=1
                if done%16==0 or done==len(indices): print(task,done,len(indices),flush=True)
                if done==len(indices): break
            assert done==len(indices)

if __name__=='__main__':
    main()

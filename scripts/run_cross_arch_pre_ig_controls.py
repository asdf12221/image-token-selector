from contextlib import nullcontext
from paired_visual_flow import block_low
from paired_answer import read_answer
import os
import torch
from transformers import AutoProcessor,AutoModelForImageTextToText
import run_multimodel_reordered_pre_ig as base

def load(name):
    torch.set_num_threads(3)
    path=base.RESOURCE/'models'/name
    processor=AutoProcessor.from_pretrained(path,local_files_only=True)
    model=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,device_map='cuda:0',disable_mmap=True,local_files_only=True).eval().requires_grad_(False)
    def prepare(spec):
        content=list(spec['content'])
        if spec.get('system'): content.insert(0,dict(type='text',text=spec['system']+'\n'))
        messages=[dict(role='user',content=content)]
        if model.config.model_type=='paligemma':
            prompt=''.join('<image>' if part['type']=='image' else part['text'] for part in content)
        else:
            prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        kw={'do_image_splitting':False} if model.config.model_type=='idefics3' else {}
        images=[part['image'] for part in content if part['type']=='image']
        return processor(text=[prompt],images=[images],return_tensors='pt',**kw).to(model.device,dtype=model.dtype)
    return model,processor.tokenizer,prepare

def measure(model,tok,prepare,task,row,i, flow=False, post=False):
    new,order,letters,gold,image_order,options=base.choices(task,row,i)
    spec=base.p.sample(task,row)
    original=prepare(spec); moved=prepare(base.p.sample(task,new))
    count=sum(p['type']=='image' for p in spec['content'])
    image_order=list(range(count)) if image_order is None else image_order
    module=model.model.connector if model.config.model_type=='idefics3' else model.model.multi_modal_projector
    if post:
        from projector_output import ProjectorOutput
        module = ProjectorOutput(module)

    captured=[]
    def capture(_,args): captured.append(args[0].detach())
    hook=module.register_forward_pre_hook(capture)
    try:
        with torch.no_grad(): logits=model(**original,use_cache=False,logits_to_keep=1).logits[0,-1].float()
    finally: hook.remove()
    raw,=captured
    assert raw.ndim==3 and len(raw)==count
    pts=tuple(raw.unbind())
    token_ids=[tok.encode(k,add_special_tokens=False) for k in letters]
    assert all(len(x)==1 for x in token_ids)
    ids=[x[0] for x in token_ids]
    pred=letters[int(logits[ids].argmax())]
    def replace(xs):
        def apply(_,args):
            value=torch.stack(xs).to(args[0])
            assert value.shape==args[0].shape
            return (value,)
        return module.register_forward_pre_hook(apply)
    def mask(letter):
        target=ids[letters.index(letter)]
        def objective(xs):
            h=replace(xs)
            try: return model(**original,use_cache=False,logits_to_keep=1).logits[0,-1,target].float()
            finally: h.remove()
        with torch.no_grad(): assert torch.equal(objective(pts),logits[target])
        with base.activation_offload(): scores,_=base.integrated_gradients(pts,objective,steps=1)
        return scores
    scores=mask(gold)
    gold_mask=[base.top_token_indices(x,50).tolist() for x in scores]
    correct=letters[order.index(letters.index(gold))]
    answers={}
    for label,keep in [('full',None),(('flow',None) if flow else (('post_mean' if post else 'mean'),gold_mask))]:
        with torch.no_grad():
            native=[]
            h=module.register_forward_pre_hook(lambda _,a: native.append(a[0].detach())) if keep is None else replace([base.retain_indices(pts,keep)[0][j] for j in image_order])
            with (block_low(model,moved,scores,image_order) if label=='flow' else nullcontext()) as blocked:
                try: out=model.generate(**moved,do_sample=False,max_new_tokens=256,use_cache=True)
                finally: h.remove()
            if keep is None:
                x,=native
                assert torch.allclose(x,raw[image_order],atol=.03,rtol=.01)
        tokens=out[0,moved.input_ids.shape[1]:].tolist()
        text=tok.decode(tokens,skip_special_tokens=True).strip()
        letter,_=base.explicit_terminal_letter(text); match=letter
        if letter is None and options and len(tokens)<256:
            candidates=[k for k,v in zip(letters,options,strict=True) if base.blink.norm(text) in {base.blink.norm(v),base.blink.norm(f'{k}. {v}'),base.blink.norm(f'({k}) {v}'),base.blink.norm(f'{k}) {v}')}]
            if len(candidates)==1: match=candidates[0]
        if flow or post:
            match = read_answer(text,len(tokens)>=256,letters,options)
        answers[label]=dict(prediction=text,letter=letter,exact_letter=match,strict_correct=letter==correct,exact_correct=match==correct,truncated=len(tokens)>=256)
    if flow:
        answers['flow']['blocked_indices_per_moved_image'] = blocked
    return dict(row=i,gold=gold,original_predicted=pred,permutation=order,reordered_gold=correct,kept_counts=list(map(len,gold_mask)),patches=list(map(len,pts)),conditions=answers)

if __name__=='__main__':
    base.load=load
    base.measure=measure
    base.main()

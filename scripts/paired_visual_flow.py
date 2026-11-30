"""Block direct decoder attention from text queries to low-IG visual keys."""
from contextlib import contextmanager
import torch

def group_scores(model, scores):
    kind = model.config.model_type
    if kind == 'idefics3':
        connector = model.model.connector
        return [connector.pixel_shuffle(s.reshape(1,-1,1), connector.scale_factor).sum(-1).flatten() for s in scores]
    if kind in ('qwen3_vl','qwen2_5_vl','qwen3_5'):
        unit = model.config.vision_config.spatial_merge_size ** 2
        return [s.reshape(-1,unit).sum(-1) for s in scores]
    if kind in ('gemma4','internvl_chat') or getattr(model,'experiment_family',None)=='intern':
        return list(scores)
    raise ValueError(f'Unsupported visual projection: {kind}')

def decoder(model):
    if getattr(model,'experiment_family',None)=='intern':
        return model.language_model.model.layers, model.img_context_token_id
    if model.config.model_type=='idefics3':
        return model.model.text_model.layers,model.config.image_token_id
    layers = model.model.language_model.layers
    if model.config.model_type == 'qwen3_5':
        kinds = model.config.text_config.layer_types
        assert len(layers)==len(kinds) and set(kinds)=={'full_attention','linear_attention'}
        layers = [layer for layer,kind in zip(layers,kinds) if kind=='full_attention']
        assert layers and all(hasattr(layer,'self_attn') for layer in layers)
    return layers,model.config.image_token_id

@contextmanager
def block_low(model, feed, scores, order, fixed_indices=None):
    layers, image_id = decoder(model)
    visual = feed.input_ids[0] == image_id
    assert len(feed.input_ids)==1 and feed.attention_mask.all()
    groups = group_scores(model,scores)
    columns = visual.nonzero().flatten().split([len(groups[j]) for j in order])
    indices = [groups[j].argsort(descending=True,stable=True)[len(groups[j])//2:] for j in order]
    if fixed_indices is not None:
        assert len(indices)==len(fixed_indices)
        indices = [torch.as_tensor(v,device=col.device,dtype=torch.long) for col,v in zip(columns,fixed_indices)]
        for col,idx in zip(columns,indices):
            assert len(idx)==(len(col)+1)//2 and len(idx.unique())==len(idx)
            assert idx.min()>=0 and idx.max()<len(col)
    blocked = torch.cat([col[idx] for col,idx in zip(columns,indices,strict=True)])
    assert len(blocked) and visual[blocked].all()
    ends = [0]*len(layers)
    handles = []
    def hook_for(i):
        def hook(module,args,kw):
            x = kw['hidden_states'] if 'hidden_states' in kw else args[0]
            q = x.shape[1]
            start = ends[i]
            assert q==len(visual) if start==0 else q==1
            end = start+q
            ends[i] = end
            mask = kw.get('attention_mask')
            query = torch.arange(start,end,device=x.device)
            is_text = ~visual if start==0 else torch.ones_like(query,dtype=torch.bool)
            if mask is None:
                assert not getattr(module,'sliding_window',None) or end<=module.sliding_window
                keys = torch.arange(end,device=x.device)
                mask = (keys[None,:]<=query[:,None])[None,None]
                if getattr(module.config,'_attn_implementation','') != 'sdpa':
                    mask = torch.zeros_like(mask,dtype=x.dtype).masked_fill(~mask,torch.finfo(x.dtype).min)
            assert mask.ndim==4 and mask.shape[-2] in (1,q)
            k = mask.shape[-1]
            offset = max(0,end-k)
            assert not offset or getattr(module,'sliding_window',None)
            cols = blocked[(blocked>=offset)&(blocked<offset+k)]-offset
            rows = is_text.nonzero().flatten()
            updated = mask.expand(*mask.shape[:2],q,k).clone()
            updated[:,:,rows[:,None],cols] = False if updated.dtype==torch.bool else torch.finfo(updated.dtype).min
            return args,{**kw,'attention_mask':updated}
        return hook
    try:
        for i,layer in enumerate(layers):
            handles.append(layer.self_attn.register_forward_pre_hook(hook_for(i),with_kwargs=True))
        yield [idx.tolist() for idx in indices]
        assert min(ends)>=len(visual) and len(set(ends))==1
    finally:
        for h in handles: h.remove()

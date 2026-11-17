"""Spatially audited patch-embedding interventions and scientific attribution maps."""
from contextlib import contextmanager
import functools
from pathlib import Path


def token_coordinates(grid,merge_size=2):
    t,h,w=map(int,grid)
    assert t==1 and h%merge_size==0 and w%merge_size==0
    return [(by*merge_size+dy,bx*merge_size+dx)
        for by in range(h//merge_size)for bx in range(w//merge_size)
        for dy in range(merge_size)for dx in range(merge_size)]


def spatial_grid(scores,grid,merge_size=2):
    import numpy as np
    coords=token_coordinates(grid,merge_size);_,h,w=map(int,grid)
    assert len(scores)==len(coords)==h*w
    result=np.empty((h,w),dtype=np.float32)
    for value,(y,x)in zip(scores,coords):result[y,x]=value
    assert np.isfinite(result).all()
    return result


def region_boxes(scores,grid,size,merge_size=2):
    width,height=size;_,h,w=map(int,grid)
    return [dict(token_index=i,grid_y=y,grid_x=x,score=float(value),positive=bool(value>0),
        original_xyxy=[x*width/w,y*height/h,(x+1)*width/w,(y+1)*height/h])
        for i,(value,(y,x))in enumerate(zip(scores,token_coordinates(grid,merge_size)))]


@contextmanager
def replace_patch_embeddings(module,points):
    import torch
    def replace(_module,_args,output):
        values=torch.cat(tuple(x.to(output.dtype)for x in points))
        assert values.shape==output.shape
        return values
    handle=module.register_forward_hook(replace)
    try:yield
    finally:handle.remove()


def checkpoint_vision(vision):
    import torch
    from torch.utils.checkpoint import checkpoint
    for block in vision.blocks:
        original=block.forward
        def wrapper(*args,_forward=original,**kwargs):
            hidden=args[0]if args else kwargs.get('hidden_states')
            if torch.is_grad_enabled()and hidden is not None and hidden.requires_grad:
                return checkpoint(functools.partial(_forward,**kwargs),*args,use_reentrant=False,preserve_rng_state=False)
            return _forward(*args,**kwargs)
        block.forward=wrapper


def save_maps(original,scores,grid,out,stem,merge_size=2):
    import numpy as np
    from PIL import Image
    out=Path(out);out.mkdir(parents=True,exist_ok=True);image=original.convert('RGB')
    values=spatial_grid(scores,grid,merge_size)
    # Symmetric per-image scale: red is positive, blue is negative, white is zero.
    scale=float(np.abs(values).max());z=values/max(scale,1e-12)
    rgb=np.ones((*z.shape,3),dtype=np.float32)
    rgb[:,:,0]-=np.maximum(-z,0);rgb[:,:,1]-=np.abs(z);rgb[:,:,2]-=np.maximum(z,0)
    heat=Image.fromarray(np.uint8(np.clip(rgb*255,0,255))).resize(image.size,Image.Resampling.NEAREST)
    positive=Image.fromarray(np.uint8((values>0)*255)).resize(image.size,Image.Resampling.NEAREST)
    paths={kind:str(out/f'{stem}_{kind}.png')for kind in ['original','signed','overlay','positive_mask']}
    image.save(paths['original']);heat.save(paths['signed']);Image.blend(image,heat,.45).save(paths['overlay']);positive.save(paths['positive_mask'])
    return dict(paths=paths,absolute_scale=scale,normalization='Per-image symmetric max absolute IG; white zero, red positive, blue negative',
        grid_shape=list(values.shape),original_size=list(image.size),regions=region_boxes(scores,grid,image.size,merge_size))

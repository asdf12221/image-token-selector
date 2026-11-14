"""Exploratory layerwise SAE analysis of saved Gold-IG-selected image positions."""
import argparse,collections,gc,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_visual_ig_ablation import prepare
OUT=ROOT/'results/gold-ig-sae-spinbench-20261112';SAE=ROOT/'models/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50';CACHE=ROOT/'results/visual-ig-spinbench-50steps-20261102/attributions/gold';PLAN=ROOT/'results/ig-selected-v-projection-20261103/selection_plan.jsonl';LAYERS=(3,15,31)
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 a=argparse.ArgumentParser();a.add_argument('--limit',type=int);args=a.parse_args()
 os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
 import torch
 from evaluation.models import Qwen
 from evaluation.protocols import load_rows,sample
 torch.set_num_threads(4);OUT.mkdir(parents=True,exist_ok=True)
 plan=[json.loads(s) for s in PLAN.read_text().splitlines()];by=collections.defaultdict(list)
 for p in plan:by[p['task']].append(p['row_index'])
 ids=sorted(set([0,138,315,1655,2205,2619]+[min(indices,key=lambda i:hashlib.sha256(f'20261112:{task}:{i}'.encode()).digest()) for task,indices in by.items()]))
 if args.limit:ids=ids[:args.limit]
 manifest=json.loads((SAE/'download_manifest.json').read_text());mf={x['rfilename']:x for x in manifest['files']}
 sources=[Path(__file__).resolve(),ROOT/'evaluation/models.py',ROOT/'evaluation/protocols.py',ROOT/'scripts/run_visual_ig_ablation.py',ROOT/'datasets/SpinBench/test.jsonl',PLAN,SAE/'config.json']
 cfg=dict(protocol='qwen-scope-gold-ig-exploratory-v1',target_model='local Qwen3.5-9B multimodal checkpoint',sae_trained_on='Qwen3.5-9B-Base; cross-checkpoint transfer, interpretability not established',hook='decoder block output residual stream, before final norm; image token positions in full original prompt',layers=list(LAYERS),sample='one hash-ranked example per task plus six fixed visualization examples; not representative random sampling',row_indices=ids,selection='within each image signed Gold-IG top floor(10%); compare remaining visual positions in same image; gold label used',sae='TopK(ReLU(h @ W_enc.T + b_enc), 50) per checkpoint demo',caveat='hidden states are context-mixed; geometry marks token positions not receptive fields; no feature labels assumed; correlations not causal',sha256={str(p.relative_to(ROOT)):digest(p) for p in sources},sae_expected={f'layer{n}.sae.pt':mf[f'layer{n}.sae.pt'] for n in LAYERS})
 cp=OUT/'config.json'
 if cp.exists():assert json.loads(cp.read_text())==cfg,'resume config mismatch'
 else:write(cp,cfg)
 rows=load_rows('spinbench');adapter=Qwen();model=adapter.model;model.requires_grad_(False);write(OUT/'model_config.json',adapter.metadata)
 for pos,index in enumerate(ids):
  path=OUT/'hidden'/f'{index:05d}.pt';path.parent.mkdir(exist_ok=True)
  if path.exists():continue
  row=rows[index];inp=prepare(adapter,sample('spinbench',row));visual=(inp.input_ids[0]==model.config.image_token_id).nonzero().flatten();attr=json.loads((CACHE/f'{index:05d}.json').read_text());counts=attr['tokens_per_image'];assert sum(counts)==len(visual) and len(counts)==len(row['images'])
  captured={};handles=[]
  for layer in LAYERS:
   def hook(module,arguments,output,layer=layer):
    h=output[0] if isinstance(output,tuple) else output
    assert h.ndim==3 and h.shape[0]==1 and h.shape[1]==inp.input_ids.shape[1]
    captured[layer]=h[0].index_select(0,visual.to(h.device)).detach().cpu()
   handles.append(model.model.language_model.layers[layer].register_forward_hook(hook))
  try:
   with torch.inference_mode():out=model(**inp,use_cache=False,logits_to_keep=1,return_dict=True)
  finally:
   for h in handles:h.remove()
  assert sorted(captured)==list(LAYERS)
  grids=inp.image_grid_thw.cpu().tolist();assert all(g[0]==1 and (g[1]//2)*(g[2]//2)==n for g,n in zip(grids,counts))
  record=dict(row_index=index,task=plan[index]['task'],question=row['problem'],images=row['images'],grids=grids,counts=counts,ig_scores=attr['scores'],ig_sha256=digest(CACHE/f'{index:05d}.json'),target_option=attr['target_option'],target_token_id=attr['target_token_id'],target_logit=float(out.logits[0,-1,attr['target_token_id']]),historical_ig_target_logit=attr['score_original'],hidden=captured)
  tmp=path.with_suffix('.tmp');torch.save(record,tmp);tmp.replace(path)
  write(OUT/'progress.json',dict(status='capture',done=pos+1,total=len(ids),row_index=index,updated_at=time.strftime('%F %T')))
  print(f'capture {pos+1}/{len(ids)} row={index} visual={len(visual)} target_logit={record["target_logit"]}',flush=True)
 del model,adapter;gc.collect();torch.cuda.empty_cache()
 for layer in LAYERS:
  sae=SAE/f'layer{layer}.sae.pt';expected=mf[sae.name];assert sae.stat().st_size==expected['size']
  state=torch.load(sae,map_location='cpu',weights_only=True,mmap=True);assert state['W_enc'].shape==(65536,4096) and state['W_dec'].shape==(4096,65536)
  we=state['W_enc'].to(device='cuda',dtype=torch.float32);be=state['b_enc'].to(device='cuda',dtype=torch.float32);wd=state['W_dec'].to(device='cuda',dtype=torch.float32);bd=state['b_dec'].to(device='cuda',dtype=torch.float32)
  sparse_dir=OUT/'sparse'/f'layer{layer:02d}';sparse_dir.mkdir(parents=True,exist_ok=True)
  for pos,index in enumerate(ids):
   dest=sparse_dir/f'{index:05d}.pt'
   if dest.exists():continue
   record=torch.load(OUT/'hidden'/f'{index:05d}.pt',map_location='cpu',weights_only=True);h=record['hidden'][layer];allids=[];allvals=[];recon_err=0.;sum_x=torch.zeros(4096,dtype=torch.float64);sum_sq=0.;n_rec=0
   for start in range(0,len(h),32):
    x=h[start:start+32].to(device='cuda',dtype=torch.float32);pre=x@we.T+be;vals,idx=torch.topk(torch.relu(pre),50,dim=-1);allids.append(idx.cpu().to(torch.int32));allvals.append(vals.cpu())
    # Reconstruction is evaluated on a deterministic prefix of each batch.
    n=min(4,len(x));ix=idx[:n];v=vals[:n];recon=(wd.T[ix]*v[:,:,None]).sum(1)+bd;target=x[:n]
    recon_err+=float(((target-recon)**2).sum());sum_sq+=float((target.double()**2).sum());sum_x+=target.double().sum(0).cpu();n_rec+=n
   output=dict(row_index=index,indices=torch.cat(allids),values=torch.cat(allvals),recon_sse=recon_err,recon_sum_sq=sum_sq,recon_sum_x=sum_x,recon_count=n_rec)
   tmp=dest.with_suffix('.tmp');torch.save(output,tmp);tmp.replace(dest)
   write(OUT/'progress.json',dict(status='encode',layer=layer,done=pos+1,total=len(ids),row_index=index,updated_at=time.strftime('%F %T')))
   print(f'encode layer={layer} {pos+1}/{len(ids)} row={index}',flush=True)
  del state,we,be,wd,bd;gc.collect();torch.cuda.empty_cache()
  summarize(layer,ids,torch)
 write(OUT/'progress.json',dict(status='complete',samples=len(ids),layers=list(LAYERS),updated_at=time.strftime('%F %T')))

def summarize(layer,ids,torch):
 # Equal image weighting avoids long images dominating the contrast.
 width=65536;sel_sum=torch.zeros(width,dtype=torch.float64);oth_sum=sel_sum.clone();sel_freq=sel_sum.clone();oth_freq=sel_sum.clone();support=torch.zeros(width,dtype=torch.int32);n_images=0;examples=collections.defaultdict(list);sse=0.;sum_sq=0.;sum_x=torch.zeros(4096,dtype=torch.float64);n_rec=0
 for index in ids:
  h=torch.load(OUT/'hidden'/f'{index:05d}.pt',map_location='cpu',weights_only=True);r=torch.load(OUT/'sparse'/f'layer{layer:02d}'/f'{index:05d}.pt',map_location='cpu',weights_only=True)
  sse+=r['recon_sse'];sum_sq+=r['recon_sum_sq'];sum_x+=r['recon_sum_x'];n_rec+=r['recon_count'];offset=0
  for image,(n,scores) in enumerate(zip(h['counts'],h['ig_scores'])):
   chosen=set(sorted(range(n),key=lambda j:(-scores[j],j))[:n//10]);other=n-len(chosen)
   if not chosen or not other:offset+=n;continue
   ii=r['indices'][offset:offset+n].long();vv=r['values'][offset:offset+n];sel=torch.tensor([j in chosen for j in range(n)],dtype=torch.bool)
   def accumulate(mask,total,frequencies):
    x=ii[mask].flatten();v=vv[mask].flatten().double();positive=v>0;x=x[positive];v=v[positive];count=int(mask.sum());total.scatter_add_(0,x,v/count);frequencies.scatter_add_(0,x,torch.ones_like(v)/count)
   accumulate(sel,sel_sum,sel_freq);accumulate(~sel,oth_sum,oth_freq)
   active=ii[sel][vv[sel]>0].unique();support[active]+=1;n_images+=1;offset+=n
 assert n_images>0
 delta=(sel_freq-oth_freq)/n_images;eligible=(support>=3).nonzero().flatten();order=eligible[torch.argsort(delta[eligible],descending=True)[:30]];top=set(order.tolist())
 for index in ids:
  h=torch.load(OUT/'hidden'/f'{index:05d}.pt',map_location='cpu',weights_only=True);r=torch.load(OUT/'sparse'/f'layer{layer:02d}'/f'{index:05d}.pt',map_location='cpu',weights_only=True);offset=0
  for image,(n,scores) in enumerate(zip(h['counts'],h['ig_scores'])):
   chosen=set(sorted(range(n),key=lambda j:(-scores[j],j))[:n//10]);ii=r['indices'][offset:offset+n];vv=r['values'][offset:offset+n]
   for j in chosen:
    for feat,val in zip(ii[j].tolist(),vv[j].tolist()):
     if feat in top and val>0:examples[feat].append(dict(row_index=index,task=h['task'],image_index=image,image=h['images'][image],grid=h['grids'][image],token_index=j,activation=val,ig_score=scores[j],question=h['question']))
   offset+=n
 features=[]
 for fid in order.tolist():
  seen=set();ex=[]
  for x in sorted(examples[fid],key=lambda x:-x['activation']):
   if x['image'] in seen:continue
   seen.add(x['image']);ex.append(x)
   if len(ex)==8:break
  features.append(dict(feature_id=fid,selected_image_count=int(support[fid]),selected_activation_frequency=float(sel_freq[fid]/n_images),other_activation_frequency=float(oth_freq[fid]/n_images),selected_mean_activation=float(sel_sum[fid]/n_images),other_mean_activation=float(oth_sum[fid]/n_images),frequency_difference=float(delta[fid]),examples=ex))
 denom=sum_sq-float((sum_x**2).sum())/n_rec
 report=dict(layer=layer,rows=len(ids),image_occurrences=n_images,reconstruction_sample_tokens=n_rec,reconstruction_explained_variance=1-sse/denom if denom>0 else None,sae_transfer='base-trained SAE applied to multimodal post-training checkpoint; exploratory only',contrast='Gold-IG top 10% vs remaining tokens, within image, averaged equally by image occurrence; exploratory uncorrected',warning='Images can repeat across examples; samples not independent; feature IDs are not semantic labels. Selected uses gold labels.',features=features)
 write(OUT/f'layer{layer:02d}_summary.json',report)
if __name__=='__main__':main()

"""Matched per-sample inference timing for full, IG-mean, and token removal."""
import hashlib,json,os,random,sys,time,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_visual_ig_ablation import prepare
from scripts.run_ig_token_removal import select_positions
OUT=ROOT/'results/spinbench-inference-speed-20261112'
PLAN=ROOT/'results/ig-selected-v-projection-20261103/selection_plan.jsonl'
def write(p,obj):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n');t.replace(p)
def main():
 os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
 import torch
 from transformers.modeling_outputs import BaseModelOutputWithPooling
 from evaluation.models import Qwen
 from evaluation.protocols import load_rows,sample
 from evaluation.visual_ig import integrated_gradients,activation_offload,checkpoint_decoder_for_attribution,retain_top_tokens
 torch.set_num_threads(4); OUT.mkdir(parents=True,exist_ok=True)
 plan=[json.loads(s) for s in PLAN.read_text().splitlines()];group={}
 for v in plan:group.setdefault(v['task'],[]).append(v['row_index'])
 ids=sorted(min(v,key=lambda i:hashlib.sha256(f'20261112:{t}:{i}'.encode()).digest()) for t,v in group.items())
 sources=[Path(__file__).resolve(),ROOT/'scripts/run_ig_token_removal.py',ROOT/'evaluation/visual_ig.py',ROOT/'evaluation/models.py',ROOT/'evaluation/protocols.py',ROOT/'scripts/run_visual_ig_ablation.py',ROOT/'datasets/SpinBench/test.jsonl',PLAN]
 cfg=dict(protocol='matched-frozen-gold-ig-50-speed-v1',sample='one deterministic hash-selected row per task; not random sample of all examples',row_indices=ids,keep_percent=50,ig_steps=50,repetitions=2,generation='original greedy up to 128; same manual incremental decoder for all three conditions',timing='wall clock with cuda synchronize; excludes model loading; reports preparation, vision, IG, cached selection and each decoder generation separately',warmup='one complete untimed row before all measurements',sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
 path=OUT/'config.json'
 if path.exists():assert json.loads(path.read_text())==cfg
 else:write(path,cfg)
 adapter=Qwen();model=adapter.model;model.requires_grad_(False);checkpoint_decoder_for_attribution(model);rows=load_rows('spinbench')
 eos=model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
 def sync():torch.cuda.synchronize()
 def clock(fn):
  sync();s=time.perf_counter();v=fn();sync();return v,time.perf_counter()-s
 def run(index,warmup=False):
  dest=OUT/'rows'/f'{index:05d}.json';dest.parent.mkdir(exist_ok=True)
  if dest.exists() and not warmup:return
  spec=sample('spinbench',rows[index]);inputs,prepare_s=clock(lambda:prepare(adapter,spec));length=inputs.input_ids.shape[-1]
  def vision():
   with torch.no_grad():return tuple(x.detach() for x in model.model.get_image_features(inputs.pixel_values,inputs.image_grid_thw,return_dict=True).pooler_output)
  features,vision_s=clock(vision);visual=torch.nonzero(inputs.input_ids[0]==model.config.image_token_id).flatten();assert len(visual)==sum(map(len,features))
  positions,delta=model.model.get_rope_index(input_ids=inputs.input_ids,mm_token_type_ids=inputs.mm_token_type_ids,image_grid_thw=inputs.image_grid_thw,attention_mask=inputs.attention_mask)
  cachepath=ROOT/'results/visual-ig-spinbench-50steps-20261102/attributions/gold'/f'{index:05d}.json';attr=json.loads(cachepath.read_text());assert attr['tokens_per_image']==[len(x) for x in features]
  feed={k:v for k,v in inputs.items() if k!='pixel_values'};feed['position_ids']=positions
  def evaluate(points):
   payload=BaseModelOutputWithPooling(pooler_output=tuple(x.to(features[0].dtype) for x in points))
   out=model.model(**feed,mm_encoder_outputs={'image':payload},use_cache=False,return_dict=True)
   return torch.nn.functional.linear(out.last_hidden_state[:,-1:,:],model.lm_head.weight[attr['target_token_id']:attr['target_token_id']+1],None).float().reshape(())
  def ig():
   with activation_offload():return integrated_gradients(features,evaluate,50)
  _,ig_s=clock(ig)
  def selection():
   scores=tuple(torch.tensor(x,dtype=torch.float32) for x in attr['scores']); changed,_=retain_top_tokens(features,scores,50)
   chosen=select_positions([len(x) for x in features],attr['scores'],50)
   return changed,chosen
  (changed,chosen),select_s=clock(selection)
  with torch.no_grad():
   emb=model.get_input_embeddings()(inputs.input_ids).clone();emb[0,visual]=torch.cat(features,dim=0).to(emb.dtype)
   emb_mean=emb.clone();emb_mean[0,visual]=torch.cat(changed,dim=0).to(emb.dtype)
   keep=torch.ones(length,dtype=torch.bool,device=emb.device);keep[visual]=False;keep[visual[torch.tensor(chosen,device=visual.device)]]=True
  def generate(mode):
   x=emb_mean if mode=='mean' else (emb[:,keep] if mode=='remove' else emb)
   pos=positions[:,:,keep] if mode=='remove' else positions
   with torch.inference_mode():
    out=model.model.language_model(inputs_embeds=x,position_ids=pos,attention_mask=torch.ones((1,x.shape[1]),dtype=torch.long,device=x.device),use_cache=True);cache=out.past_key_values
    token=int(model.lm_head(out.last_hidden_state[:,-1:,:]).argmax(-1).item());tokens=[token]
    while token not in eos and len(tokens)<128:
     step=len(tokens)-1;tok=torch.tensor([[token]],device=x.device);pos2=torch.full((3,1,1),length+int(delta.item())+step,device=x.device,dtype=positions.dtype)
     mask=torch.ones((1,x.shape[1]+len(tokens)),device=x.device,dtype=torch.long)
     out=model.model.language_model(input_ids=tok,position_ids=pos2,attention_mask=mask,past_key_values=cache,use_cache=True);cache=out.past_key_values
     token=int(model.lm_head(out.last_hidden_state[:,-1:,:]).argmax(-1).item());tokens.append(token)
   return tokens
  measures={m:[] for m in ('full','mean','remove')}; predictions={}
  for rep in range(2):
   modes=list(measures);random.Random(index*10+rep+20261112).shuffle(modes)
   for mode in modes:
    tokens,sec=clock(lambda:generate(mode));measures[mode].append(sec);predictions.setdefault(mode,tokens);assert predictions[mode]==tokens
  old=json.loads((ROOT/'results/visual-ig-token-removal-spinbench-20261112/full/rows'/f'{index:05d}.json').read_text())
  expected=next(c for c in old['conditions'] if c['target']=='gold' and c['keep_percent']==50)
  assert predictions['full']==old['baseline']['generated_token_ids'] and predictions['remove']==expected['generated_token_ids'],'benchmark output mismatch with completed experiment'
  record=dict(row_index=index,task=plan[index]['task'],prepare_seconds=prepare_s,vision_seconds=vision_s,ig_seconds=ig_s,selection_seconds=select_s,decoder_seconds=measures,generated_tokens={k:len(v) for k,v in predictions.items()},prompt_tokens_full=length,prompt_tokens_remove=int(keep.sum()),visual_tokens=len(visual),visual_kept=len(chosen),full_and_removal_match_previous=True)
  if not warmup:write(dest,record)
  print(f'row={index} warmup={warmup} ig={ig_s:.2f}s decoder='+str({k:round(statistics.mean(v),3) for k,v in measures.items()}),flush=True)
 def summarize():
  records=[json.loads(p.read_text()) for p in sorted((OUT/'rows').glob('*.json'))]
  if not records:return
  def stat(xs):return dict(mean=statistics.mean(xs),median=statistics.median(xs),min=min(xs),max=max(xs))
  report=dict(count=len(records),expected=len(ids),complete=len(records)==len(ids),ig_seconds=stat([r['ig_seconds'] for r in records]),vision_seconds=stat([r['vision_seconds'] for r in records]),prepare_seconds=stat([r['prepare_seconds'] for r in records]),selection_seconds=stat([r['selection_seconds'] for r in records]),decoder_seconds={m:stat([statistics.mean(r['decoder_seconds'][m]) for r in records]) for m in ('full','mean','remove')},note='Each decoder condition can generate a different number of output tokens. End-to-end IG includes preparing the input, full vision encoding, one 50-step IG and selected decoding. Gold-IG uses the answer label.')
  for m in ('full','mean','remove'):report['decoder_seconds'][m]['generated_token_count']=stat([r['generated_tokens'][m] for r in records])
  write(OUT/'summary.json',report)
 run(ids[0],True)
 for i in ids:run(i);summarize()
if __name__=='__main__':main()

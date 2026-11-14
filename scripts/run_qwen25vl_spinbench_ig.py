"""Qwen2.5-VL-7B SpinBench: native baseline and 50-step signed IG retention."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/spinbench-qwen25vl-gold-ig-20261112';KEEPS=(10,25,50,75,90);SEED=20261112

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def setup():
 paths=[Path(__file__).resolve(),ROOT/'evaluation/protocols.py',ROOT/'evaluation/visual_ig.py',ROOT/'scripts/run_visual_ig_ablation.py',ROOT/'datasets/SpinBench/test.jsonl',ROOT/'models/Qwen2.5-VL-7B-Instruct/download_manifest.json']
 config=dict(protocol='qwen25vl-spinbench-ig-v1',model='Qwen/Qwen2.5-VL-7B-Instruct',seed=SEED,expected=2739,steps=50,targets=['gold','model'],keep_percentages=list(KEEPS),random_control=True,
  ig='50 right endpoint steps; same-image original-token mean baseline; signed token sum; gold or original-candidate-argmax letter next-token logit',replacement='retain top floor(N*p/100) per image; remaining token vectors original same-image mean; prompt and positions preserved',random='same image fixed seed permutation shared across ratios',generation='native chat template; original SpinBench text and images; do_sample false; max_new_tokens 128',vision='Qwen2.5-VL processor and qwen_vl_utils image_patch_size=14; do_resize=False after utility processing',model_logits_definition='original prompt candidate-letter next-token logits; fixed across path',sha256={str(x.relative_to(ROOT)):sha(x) for x in paths})
 path=OUT/'manifest.json'
 if path.exists():assert json.loads(path.read_text())==config,'Manifest/source mismatch'
 else:write(path,config)
 return config

def worker(a):
 import torch,transformers
 from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
 from transformers.modeling_outputs import BaseModelOutputWithPooling
 from qwen_vl_utils import process_vision_info
 from evaluation.protocols import load_rows,sample,score
 from evaluation.visual_ig import activation_offload,checkpoint_decoder_for_attribution,integrated_gradients,retain_top_tokens
 from scripts.run_visual_ig_ablation import option_letters
 manifest=setup();torch.set_num_threads(4);rows=load_rows('spinbench');assert len(rows)==manifest['expected']
 assert torch.cuda.is_available(),'CUDA unavailable'
 model=Qwen2_5_VLForConditionalGeneration.from_pretrained(str(ROOT/'models/Qwen2.5-VL-7B-Instruct'),dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa',local_files_only=True).eval();model.requires_grad_(False)
 processor=AutoProcessor.from_pretrained(str(ROOT/'models/Qwen2.5-VL-7B-Instruct'),local_files_only=True);device=model.get_input_embeddings().weight.device
 checkpoint_decoder_for_attribution(model)
 write(OUT/'workers'/f'{a.label}-model.json',dict(transformers=transformers.__version__,torch=torch.__version__,processor=processor.image_processor.to_dict(),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),dtype='bfloat16',attention='sdpa'))
 def inputs_for(spec):
  msgs=[]
  if spec.get('system'):msgs.append({'role':'system','content':spec['system']})
  msgs.append({'role':'user','content':spec['content']})
  prompt=processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
  images,videos,kw=process_vision_info(msgs,image_patch_size=14,return_video_kwargs=True,return_video_metadata=True);assert videos is None
  return processor(text=[prompt],images=images,videos=None,video_metadata=None,do_resize=False,return_tensors='pt',**kw).to(device)
 def progress(**kwargs):write(OUT/'workers'/f'{a.label}.json',dict(pid=os.getpid(),label=a.label,updated_at=time.strftime('%F %T'),**kwargs))
 indices=([0,238,2619] if a.smoke else range(a.start,a.end)); output=OUT/('smoke' if a.smoke else 'rows')
 for index in indices:
  dest=output/f'{index:05d}.json'
  if dest.exists():continue
  started=time.monotonic();progress(status='running',row_index=index,phase='prepare');row=rows[index];inputs=inputs_for(sample('spinbench',row));length=inputs.input_ids.shape[-1]
  assert inputs.input_ids.shape[0]==1 and bool(inputs.attention_mask.all())
  def native_generate():
   model.model.rope_deltas=None
   with torch.inference_mode():out=model.generate(**inputs,max_new_tokens=128,do_sample=False,use_cache=True)
   ids=out[0,length:].cpu().tolist();return ids,processor.tokenizer.decode(ids,skip_special_tokens=True).strip()
  progress(status='running',row_index=index,phase='baseline');baseline_ids,baseline=native_generate()
  with torch.no_grad():features=tuple(x.detach() for x in model.model.get_image_features(inputs.pixel_values,inputs.image_grid_thw,return_dict=True).pooler_output)
  original=model.model.get_image_features
  def generate_features(changed):
   calls=[0]
   def override(pixel_values,image_grid_thw=None,**kwargs):
    calls[0]+=1;return BaseModelOutputWithPooling(pooler_output=changed)
   model.model.get_image_features=override
   try:ids,pred=native_generate()
   finally:model.model.get_image_features=original
   assert calls[0]==1,calls
   return dict(prediction=pred,generated_token_ids=ids,score=score('spinbench',row,pred),generated_tokens=len(ids),budget_exhausted=len(ids)>=128)
  if a.smoke:
   identical=generate_features(features);assert identical['generated_token_ids']==baseline_ids,(index,'native/cached identity mismatch')
  feed={k:v for k,v in inputs.items() if k!='pixel_values'}
  feed['position_ids'],_=model.model.get_rope_index(input_ids=inputs.input_ids,mm_token_type_ids=inputs.mm_token_type_ids,image_grid_thw=inputs.image_grid_thw,attention_mask=inputs.attention_mask)
  with torch.no_grad():
   logits=model(**feed,mm_encoder_outputs={'image':BaseModelOutputWithPooling(pooler_output=features)},use_cache=False,logits_to_keep=1,return_dict=True).logits[0,-1].float()
  letters=option_letters(row['problem']);tokens=[processor.tokenizer.encode(x,add_special_tokens=False) for x in letters];assert all(len(x)==1 for x in tokens)
  tokens=[x[0] for x in tokens];gold=row['answer'].strip();assert gold in letters
  model_idx=max(range(len(letters)),key=lambda j:float(logits[tokens[j]])); targets={'gold':gold,'model':letters[model_idx]};counts=[len(x) for x in features]
  attrs={}
  for target,letter in targets.items():
   cache=OUT/'attributions'/target/f'{index:05d}.json'
   if cache.exists():
    attr=json.loads(cache.read_text());assert attr['target_option']==letter and attr['tokens_per_image']==counts
   else:
    if target=='model' and letter==targets['gold']:
     attr=dict(attrs['gold']);attr['target_mode']='model';attr['reused_gold_same_target']=True
    else:
     token_id=tokens[letters.index(letter)]
     def evaluate(points):
      payload=BaseModelOutputWithPooling(pooler_output=tuple(x.to(features[0].dtype) for x in points));out=model.model(**feed,mm_encoder_outputs={'image':payload},use_cache=False,return_dict=True)
      weight=model.lm_head.weight[token_id:token_id+1];bias=model.lm_head.bias
      return torch.nn.functional.linear(out.last_hidden_state[:,-1:,:],weight,bias[token_id:token_id+1] if bias is not None else None).float().reshape(())
     def step(k,n,v):
      if k==1 or k%5==0:progress(status='running',row_index=index,phase='ig',target=target,step=k,total_steps=n)
     with activation_offload():scores,diag=integrated_gradients(features,evaluate,50,step)
     attr=dict(row_index=index,target_mode=target,target_option=letter,target_token_id=token_id,tokens_per_image=counts,scores=[s.cpu().tolist() for s in scores],diagnostics=diag,steps=50,reused_gold_same_target=False)
    if not a.smoke:write(cache,attr)
   attrs[target]=attr
  generator=torch.Generator(device='cpu').manual_seed(SEED+index);random_scores=[]
  for n in counts:
   order=torch.randperm(n,generator=generator);rank=torch.empty(n);rank[order]=torch.arange(n,dtype=torch.float32);random_scores.append(-rank)
  conditions=[]
  for target in ('gold','model','random'):
   scores=random_scores if target=='random' else tuple(torch.tensor(s,dtype=torch.float32) for s in attrs[target]['scores'])
   for keep in ((50,) if a.smoke else KEEPS):
    progress(status='running',row_index=index,phase='generate',target=target,keep_percent=keep)
    with torch.no_grad():changed,checks=retain_top_tokens(features,scores,keep)
    r=generate_features(changed);r.update(target=target,keep_percent=keep,checks=checks);conditions.append(r)
  rec=dict(row_index=index,task=score('spinbench',row,baseline).get('task'),baseline=dict(prediction=baseline,generated_token_ids=baseline_ids,score=score('spinbench',row,baseline)),targets=targets,candidate_logits={k:float(logits[t]) for k,t in zip(letters,tokens)},tokens_per_image=counts,image_grid_thw=inputs.image_grid_thw.tolist(),smoke_native_equals_cached=True if a.smoke else None,conditions=conditions,seconds=time.monotonic()-started)
  write(dest,rec);print(f'row={index} smoke={a.smoke} correct={rec["baseline"]["score"]["correct"]} targets={targets} time={rec["seconds"]:.1f}',flush=True)
  del features,inputs,attrs,conditions,logits;torch.cuda.empty_cache()
 progress(status='complete')
if __name__=='__main__':
 os.environ.update(TOKENIZERS_PARALLELISM='false',SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0')
 p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int,default=2739);p.add_argument('--label',default='worker');p.add_argument('--smoke',action='store_true');a=p.parse_args();worker(a)

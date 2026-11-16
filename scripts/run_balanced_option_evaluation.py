"""Balanced option orders, complete justified outputs and label-blind adjudication."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
RESOURCE=Path('/home/jingyue/icml2027')

def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)

def setup(args,dataset):
    from evaluation.option_permutation import balanced_permutations
    indices=list(range(len(dataset))) if not args.indices else sorted(map(int,args.indices.split(',')))
    sources=['scripts/run_balanced_option_evaluation.py','evaluation/option_permutation.py','evaluation/models.py']
    manifest=dict(protocol='balanced-option-justification-v1',indices=indices,expected=len(indices),
        permutation_trials=sum(len(balanced_permutations(dataset[i],i)) for i in indices),conditions=['full','frozen_gold_positive'],
        budget=256,retry_budget=768,batch_size=args.batch_size,chunk_size=args.chunk_size,
        decoding='greedy; short evidence justification and one terminal answer tag; halve batch on OOM',
        permutation='Identity plus powers of a seeded random candidate cycle; each candidate occupies each letter once. Temporal/reference images fixed.',
        mask_policy='Reuse ORIGINAL-prompt Gold-positive masks and move them with candidate images. No IG recomputation after prompt/permutation changes; oracle frozen-mask control.',
        selection='Exclude incomplete/invalid/conflicting-final outputs and nonexistent option references; retry once. Map valid votes to original candidate identity. Review EVERY question/condition against the same images, without ground truth, including unanimous votes. Invalid review falls back to unique valid-vote winner; unresolved cases abstain.',
        quality_scope='Structural completion, explicit-final consistency and same-model evidence review; no claim of guaranteed visual correctness or independent human verification.',
        gold_policy='Answers used only for final scoring and pre-existing oracle mask. No correct-answer field passed to prompt construction, votes or review.',
        dataset_sha256=sha(RESOURCE/'datasets/SpinBench/test.jsonl'),sources={s:sha(ROOT/s) for s in sources})
    path=args.output/'manifest.json'
    if path.exists():assert read(path)==manifest,'Manifest changed; use a new output directory.'
    else:
        write(path,manifest)
        for name in sources:
            dest=args.output/'sources'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
    return indices

def run(args):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu),TOKENIZERS_PARALLELISM='false',SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0')
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    import evaluation.models as models
    import evaluation.protocols as protocols
    from evaluation.option_permutation import balanced_permutations,transform,assess,votes
    models.ROOT=protocols.ROOT=RESOURCE;torch.set_num_threads(3)
    dataset=protocols.load_rows('spinbench');indices=setup(args,dataset)
    adapter=models.Qwen();model=adapter.model;model.requires_grad_(False)
    tokenizer=adapter.processor.tokenizer;tokenizer.padding_side='left'
    write(args.output/f'environment-shard{args.shard_index}.json',dict(**adapter.metadata,batch_size=args.batch_size))
    image_token=adapter.processor.image_token;image_id=tokenizer.convert_tokens_to_ids(image_token)
    eos=model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])

    def encode(spec,grids,extra=''):
        parts=spec['problem'].split('<image>');content=[]
        for j,part in enumerate(parts):
            if part:content.append(dict(type='text',text=part))
            if j<len(spec['images']):content.append(dict(type='image',image=str(RESOURCE/'datasets/SpinBench'/spec['images'][j])))
        if extra:content.append(dict(type='text',text=extra))
        text=adapter.processor.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        chunks=text.split(image_token);assert len(chunks)==len(grids)+1
        expanded=chunks[0]
        for chunk,grid in zip(chunks[1:],grids):expanded+=image_token*(int(grid[0])*int(grid[1])*int(grid[2])//4)+chunk
        return expanded

    def generate_batch(batch,budget):
        texts=[encode(j['spec'],j['grids'],j.get('extra','')) for j in batch]
        feed=tokenizer(texts,padding=True,return_tensors='pt',add_special_tokens=False).to(adapter.device)
        feed['mm_token_type_ids']=(feed['input_ids']==image_id).long()
        feed['image_grid_thw']=torch.tensor([g for j in batch for g in j['grids']],dtype=torch.long,device=adapter.device)
        points=tuple(x for j in batch for x in j['points'])
        assert int((feed['input_ids']==image_id).sum())==sum(len(x) for x in points)
        model.model.rope_deltas=None
        with torch.inference_mode():out=model.generate(**feed,mm_encoder_outputs={'image':BaseModelOutputWithPooling(pooler_output=points)},max_new_tokens=budget,do_sample=False,use_cache=True)
        result=[]
        for j,tokens in zip(batch,out[:,feed['input_ids'].shape[1]:].cpu().tolist()):
            cut=next((k+1 for k,t in enumerate(tokens) if t in eos),len(tokens));tokens=tokens[:cut]
            exhausted=len(tokens)==budget and (not tokens or tokens[-1] not in eos)
            text=tokenizer.decode(tokens,skip_special_tokens=True).strip()
            result.append(dict(prediction=text,generated_token_ids=tokens,generated_tokens=len(tokens),budget_exhausted=exhausted,
                quality=assess(text,j['spec']['letters'],exhausted)))
        return result

    def safe_generate(batch,budget):
        try:
            result=generate_batch(batch,budget)
        except torch.OutOfMemoryError:
            result=None
        # Retry after leaving the exception handler, releasing its CUDA traceback.
        if result is not None:return result
        torch.cuda.empty_cache()
        if len(batch)==1:raise RuntimeError('Single-sample generation does not fit available GPU memory.')
        middle=len(batch)//2
        print(f'Adaptive batch split: {len(batch)} -> {middle}+{len(batch)-middle}',flush=True)
        return safe_generate(batch[:middle],budget)+safe_generate(batch[middle:],budget)

    def batch_generate(jobs,budget):
        result=[]
        for start in range(0,len(jobs),args.batch_size):result.extend(safe_generate(jobs[start:start+args.batch_size],budget))
        return result

    smoked=False
    completed=0
    def evaluate_chunk(chunk):
        nonlocal smoked,completed
        began=time.monotonic();contexts={};jobs=[]
        for i in chunk:
            row=dataset[i]
            saved=torch.load(ROOT/f'results/object-region-spinbench-20261103/rows/{i:05d}/tokens.pt',map_location='cpu',weights_only=True)
            hist=read(ROOT/f'results/gold-ig-positive-spinbench-20261115/rows/{i:05d}.json')
            features=[r['original_features'].to(adapter.device) for r in saved]
            grids=[r['image_grid_thw'] for r in saved];masked=[]
            for x,ret in zip(features,hist['conditions']['main']['retention']):
                assert len(x)==ret['tokens']
                z=x.float().mean(0,keepdim=True).to(x.dtype).expand_as(x).clone();z[ret['kept_indices']]=x[ret['kept_indices']];masked.append(z)
            specs=[transform(row,p) for p in balanced_permutations(row,i)]
            contexts[i]=dict(hist=hist,conditions={})
            if not smoked:
                from scripts.run_visual_ig_ablation import prepare
                native=prepare(adapter,protocols.sample('spinbench',specs[0]))
                fast=tokenizer(encode(specs[0],grids),return_tensors='pt',add_special_tokens=False).to(adapter.device)
                assert torch.equal(native.input_ids,fast.input_ids)
                assert torch.equal(native.mm_token_type_ids,(fast.input_ids==image_id).long())
                assert native.image_grid_thw.tolist()==grids
                write(args.output/f'tokenization-smoke-shard{args.shard_index}.json',dict(row_index=i,input_ids_exact=True,mm_token_types_exact=True,image_grids_exact=True))
                del native,fast
                smoked=True
            for condition,points in [('full',features),('frozen_gold_positive',masked)]:
                for k,spec in enumerate(specs):
                    order=spec['image_order'];jobs.append(dict(row_index=i,condition=condition,permutation_index=k,spec=spec,
                        grids=[grids[j] for j in order],points=tuple(points[j] for j in order)))
        outputs=batch_generate(jobs,256)
        smoke_path=args.output/f'batch-smoke-shard{args.shard_index}.json'
        if not smoke_path.exists():
            single=batch_generate(jobs[:1],256)[0]
            write(smoke_path,dict(row_index=jobs[0]['row_index'],single_batch_tokens_exact=single['generated_token_ids']==outputs[0]['generated_token_ids'],
                single_quality=single['quality'],batch_quality=outputs[0]['quality'],single_prediction=single['prediction'],batch_prediction=outputs[0]['prediction']))
        attempts=[[r] for r in outputs]
        invalid=[k for k,r in enumerate(outputs) if not r['quality']['valid']]
        retries=[]
        for k in invalid:
            j=dict(jobs[k])
            if not outputs[k]['budget_exhausted']:
                j['extra']='\nProvide a complete, concise evidence statement followed by a single terminal <answer>X</answer> tag. Use only available option letters. Check that the letter and justification agree.'
            retries.append(j)
        for k,r in zip(invalid,batch_generate(retries,768)):
            attempts[k].append(r);outputs[k]=r
        reviews=[];review_keys=[]
        for i,context in contexts.items():
            for condition in ['full','frozen_gold_positive']:
                trials=[]
                for j,r,a in zip(jobs,outputs,attempts):
                    if j['condition']!=condition or j['row_index']!=i:continue
                    answer=r['quality']['answer'];mapping=j['spec']['new_to_original']
                    mapped=chr(65+mapping[ord(answer)-65]) if r['quality']['valid'] else None
                    trials.append(dict(permutation_index=j['permutation_index'],new_to_original=mapping,image_order=j['spec']['image_order'],
                        mapped_answer=mapped,**r,attempts=a))
                vote=votes(trials);context['conditions'][condition]=dict(trials=trials,vote=vote)
                lines=['\nReview ALL option-order responses below against the images and original option labels above. Check visible grounding, the specified viewpoint/rotation, letter mappings and consistency. Correct unsupported claims even when all votes agree. Select the best-supported ORIGINAL option. Give at most two sentences of evidence and exactly one terminal <answer>X</answer> tag.']
                for t in trials:
                    mapping=', '.join(f'{chr(65+k)} -> original {chr(65+j)}' for k,j in enumerate(t['new_to_original']))
                    lines.append(f"Order {t['permutation_index']} ({mapping}); complete/valid={t['quality']['valid']}; original mapped choice={t['mapped_answer']}; response: {t['prediction']}")
                base=next(j for j in jobs if j['condition']==condition and j['row_index']==i and j['permutation_index']==0)
                reviews.append(dict(base,extra='\n'.join(lines)));review_keys.append((i,condition))
        for (i,name),r in zip(review_keys,batch_generate(reviews,768)):contexts[i]['conditions'][name]['review']=r
        for i,context in contexts.items():
            row=dataset[i];hist=context['hist'];conditions=context['conditions']
            # Labels enter only after every trial, vote, quality check and review.
            for name,c in conditions.items():
                review=c['review'];winner=c['vote']['winner']
                if review['quality']['valid']:answer=review['quality']['answer'];source='review'
                else:answer=winner;source='valid_vote_after_invalid_review' if winner else 'abstain'
                identity=c['trials'][0]
                c.update(selected_answer=answer,selection_source=source,
                    score=dict(correct=answer==row['answer'],parsed=answer),
                    identity_score=dict(correct=identity['mapped_answer']==row['answer'],parsed=identity['mapped_answer']),
                    vote_score=dict(correct=winner==row['answer'],parsed=winner))
            elapsed=time.monotonic()-began
            record=dict(row_index=i,task=row['metadata']['task_type'],conditions=conditions,chunk_seconds=elapsed,chunk_size=len(chunk),
                mask_features_sha256=hist['features_sha256'],mask_attribution_sha256=hist['attribution_sha256'])
            write(args.output/f'rows/{i:05d}.json',record)
        completed+=len(chunk)
        write(args.output/f'progress-shard{args.shard_index}.json',dict(completed_this_worker=completed,expected_global=len(indices),row_index=chunk[-1],chunk_seconds=time.monotonic()-began))
        print(f"worker={args.shard_index} done={completed} rows={chunk[0]}..{chunk[-1]} chunk_sec={time.monotonic()-began:.1f}",flush=True)

    # Cooperative chunk locks allow an additional idle GPU to join safely.
    for start in range(0,len(indices),args.chunk_size):
        candidate=indices[start:start+args.chunk_size]
        lock_path=args.output/f'locks/chunk-{start:05d}.lock';lock_path.parent.mkdir(exist_ok=True)
        with lock_path.open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            chunk=[i for i in candidate if not (args.output/f'rows/{i:05d}.json').exists()]
            if chunk:evaluate_chunk(chunk)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--indices');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--shard-count',type=int,default=1);p.add_argument('--batch-size',type=int,default=16);p.add_argument('--chunk-size',type=int,default=8)
    run(p.parse_args())

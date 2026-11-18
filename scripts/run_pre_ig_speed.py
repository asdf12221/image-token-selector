"""SpinBench nested right-endpoint pre-projector IG and independent CUDA timing."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_full_preprojector_gold_ig_recovery import RESOURCE, prepare, sha, write_json
from scripts.audit_cross_task_image_shuffle import explicit_terminal_letter
from evaluation.visual_ig import (activation_offload, checkpoint_decoder_for_attribution,
                                  integrated_gradients, per_image_means, top_token_indices)
from evaluation.entropy_ig_retention import retain_indices

HISTORY=ROOT/'results/full-preprojector-gold-ig-20261117'
PLAN=ROOT/'results/preprojector-gold-ig-20261116/manifest.json'
STEPS=(1,5,10)
RULES=('top50','positive')
BUDGETS=(8192,16384,32768)


def read(path):
    return json.loads(path.read_text())


def nested(features,evaluate,progress=None,extend=False):
    import torch
    means=per_image_means(features)
    delta=tuple(x.float()-m.float() for x,m in zip(features,means))
    sums={s:[torch.zeros_like(d) for d in delta] for s in STEPS}
    def node(t):
        points=tuple((m.float()+t*d).detach().requires_grad_(True) for m,d in zip(means,delta))
        with torch.enable_grad():
            value=evaluate(points)
            assert value.ndim==0 and torch.isfinite(value)
            grads=torch.autograd.grad(value,points)
        assert all(torch.isfinite(g).all() for g in grads)
        return grads,value.detach()
    retained={}
    for k in range(1,11):
        grads,value=node(k/10)
        if extend: retained[5*k]=tuple(g.detach().cpu() for g in grads)
        for s in STEPS:
            if k%(10//s)==0:
                for acc,g in zip(sums[s],grads): acc.add_(g.detach())
        if progress: progress(k)
    if extend:
        sums[50]=[torch.zeros_like(d) for d in delta]
        for k in range(1,51):
            grads=retained.pop(k) if k%5==0 else node(k/50)[0]
            for acc,g in zip(sums[50],grads): acc.add_(g.detach().to(acc.device))
    with torch.no_grad():
        base=float(evaluate(tuple(m.float().expand_as(x) for m,x in zip(means,features))))
    endpoint=float(value)
    result={}
    for s,acc in sums.items():
        scores=tuple((d*(g/s)).sum(-1).detach() for d,g in zip(delta,acc))
        total=sum(float(x.sum()) for x in scores)
        result[s]=(scores,dict(steps=s,score_original=endpoint,score_mean_baseline=base,
            ig_sum=total,completeness_residual=total-(endpoint-base)))
    return result


def mask(scores,rule):
    return [top_token_indices(x,50).tolist() if rule=='top50' else
            x.gt(0).nonzero(as_tuple=True)[0].tolist() for x in scores]


def score(result,gold,source):
    result=dict(result)
    letter,rule=explicit_terminal_letter(result['prediction'])
    return dict(result,terminal_letter=letter,terminal_rule=rule,terminal_correct=letter==gold,source=source)


def setup(out):
    hist=read(HISTORY/'manifest.json');prior=read(PLAN)
    assert prior['model']==hist['model']=='Qwen3.5-9B'
    assert hist['generation']['budgets']==list(BUDGETS) and not hist['generation']['enable_thinking'] and not hist['generation']['do_sample']
    assert hist['prior_selection_sha256']==sha(PLAN)
    ids=[x['row_index'] for x in prior['plan']]
    assert len(ids)==len(set(ids))==256
    assert sha(RESOURCE/'datasets/SpinBench/test.jsonl')==hist['dataset_sha256']
    assert sha(Path(hist['modeling_source']))==hist['modeling_source_sha256']
    for ref in ('evaluation/visual_ig.py','evaluation/models.py','evaluation/protocols.py',
                'evaluation/entropy_ig_retention.py','scripts/run_visual_ig_ablation.py'):
        assert sha(ROOT/ref)==hist['sources'][ref],ref
    manifest=dict(plan=ids,selection_sha256=sha(PLAN),full_manifest_sha256=sha(HISTORY/'manifest.json'),
        remote_commit='20ce6ff85f0f1a77cc3e654f8c0e6bc29a4eef9d',
        protocol_sha256=sha(ROOT/'docs/pre-ig-speed-benchmark-20261118.md'),
        runner_sha256=sha(Path(__file__)),generation=hist['generation'],model=hist['model'],
        dataset_sha256=hist['dataset_sha256'],offload=True,checkpoint=True)
    if (out/'manifest.json').exists():
        assert read(out/'manifest.json')==manifest,'Existing run uses a different configuration'
    else:
        write_json(out/'manifest.json',manifest)
        snapshot=out/'source'/Path(__file__).name
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        snapshot.write_bytes(Path(__file__).read_bytes())
    return manifest,hist


class Runtime:
    def __init__(self):
        import torch
        import evaluation.models as models
        import evaluation.protocols as p
        from transformers.modeling_outputs import BaseModelOutputWithPooling
        os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
        models.ROOT=p.ROOT=RESOURCE
        torch.set_num_threads(3)
        assert torch.cuda.device_count()==1
        self.torch,self.p,self.payload=torch,p,BaseModelOutputWithPooling
        self.adapter=models.Qwen()
        self.model=self.adapter.model.requires_grad_(False)
        checkpoint_decoder_for_attribution(self.model)
        self.rows=p.load_rows('spinbench')
        historical=read(HISTORY/'environment_0.json')
        assert json.loads(json.dumps(self.adapter.metadata))==historical,(self.adapter.metadata,historical)

    def encode(self,i,hist):
        torch=self.torch; row=self.rows[i]
        path=HISTORY/'rows'/f'{i:05d}.json'
        record=read(path)
        assert record['row_index']==i and record['gold']==row['answer'].strip()
        assert record['prompt']==row['problem'] and record['images']==row['images']
        attr_path=Path(record['pre_attribution_path'])
        assert attr_path.resolve()==(HISTORY/'attributions'/f'{i:05d}.json').resolve()
        assert sha(attr_path)==record['pre_attribution_sha256']
        attr=read(attr_path)
        assert attr['steps']==50 and attr['row_index']==i and attr['target_option']==record['gold']
        inputs=prepare(self.adapter,self.p.sample('spinbench',row))
        torch.cuda.synchronize()
        started=time.perf_counter()
        with torch.no_grad():
            encoded=self.model.model.get_image_features(inputs.pixel_values,inputs.image_grid_thw,return_dict=True)
        torch.cuda.synchronize()
        encoding=time.perf_counter()-started
        post=tuple(x.detach() for x in encoded.pooler_output)
        sizes=[len(x) for x in post]
        assert self.model.config.vision_config.spatial_merge_size==2
        pre=tuple(x.detach() for x in encoded.last_hidden_state.split([4*n for n in sizes]))
        assert inputs.image_grid_thw.tolist()==record['image_grid_thw']
        assert [len(x) for x in pre]==record['pre_tokens_per_image']==attr['pre_tokens_per_image']
        assert sizes==record['post_tokens_per_image']==attr['post_tokens_per_image']
        feature=Path(record['feature_path'])
        assert sha(feature)==record['feature_sha256']==hist['plan'][i]['feature_sha256']
        cached=torch.load(feature,map_location='cpu',weights_only=True)
        assert len(cached)==len(post) and all(torch.equal(a.cpu(),b['original_features']) for a,b in zip(post,cached))
        def project(points):
            return tuple(self.model.model.visual.merger(torch.cat(tuple(x.to(post[0].dtype) for x in points))).split(sizes))
        with torch.no_grad():
            assert all(torch.equal(a,b) for a,b in zip(project(pre),post))
        feed={k:v for k,v in inputs.items() if k!='pixel_values'}
        with torch.no_grad():
            feed['position_ids'],_=self.model.model.get_rope_index(input_ids=inputs.input_ids,
                mm_token_type_ids=inputs.mm_token_type_ids,image_grid_thw=inputs.image_grid_thw,attention_mask=inputs.attention_mask)
        tokenizer=self.adapter.processor.tokenizer
        target=tokenizer.encode(record['gold'],add_special_tokens=False)
        assert target==[attr['target_token_id']]
        t=target[0]; n=inputs.input_ids.shape[1]
        def evaluate(points):
            visual=self.payload(pooler_output=project(points))
            v=self.model.model(**feed,mm_encoder_outputs={'image':visual},use_cache=False,return_dict=True)
            head=self.model.lm_head
            return torch.nn.functional.linear(v.last_hidden_state[:,-1:,:],head.weight[t:t+1],
                None if head.bias is None else head.bias[t:t+1]).float().reshape(())
        def generate(kept):
            with torch.no_grad():
                changed,checks=retain_indices(pre,kept)
                payload=self.payload(pooler_output=project(changed))
                gfeed={k:v for k,v in feed.items() if k!='position_ids'}
                attempts=[]
                for budget in BUDGETS:
                    assert n+budget<=self.model.config.text_config.max_position_embeddings
                    self.model.model.rope_deltas=None
                    output=self.model.generate(**gfeed,mm_encoder_outputs={'image':payload},max_new_tokens=budget,
                                               do_sample=False,use_cache=True)
                    ids=output[0,n:].tolist()
                    eos=self.model.generation_config.eos_token_id
                    eos={eos} if isinstance(eos,int) else set(eos)
                    ended=bool(ids and ids[-1] in eos)
                    prediction=tokenizer.decode(ids,skip_special_tokens=True).strip()
                    attempts.append(dict(prediction=prediction,generated_token_ids=ids,budget=budget,
                        budget_exhausted=not ended,ended_with_eos=ended))
                    if ended: break
            return dict(prediction=prediction,attempts=attempts,retention=checks,
                       generation=dict(input_tokens=n,generated_tokens=len(ids),budget=budget,budget_exhausted=not ended))
        ref={k:record['conditions'][v] for k,v in [('baseline','baseline'),('50_top50','pre_gold_top50'),('50_positive','pre_gold_positive')]}
        for v in ref.values():
            assert v['generation']['input_tokens']==n and v['prediction']==v['attempts'][-1]['prediction']
            assert [a['budget'] for a in v['attempts']]==list(BUDGETS[:len(v['attempts'])])
            assert tokenizer.decode(v['attempts'][-1]['generated_token_ids'],skip_special_tokens=True).strip()==v['prediction']
        return pre,evaluate,generate,attr,ref,encoding,n,path


def run(args,manifest,hist,rt):
    torch=rt.torch
    ids=manifest['plan']
    if args.mode=='smoke': ids=ids[:2]
    ids=ids[args.worker::args.workers]
    out=args.output
    progress=out/f'{args.mode}-{args.worker}.json'
    for i in ids:
        dest=out/'rows'/f'{i:05d}.json'
        if dest.exists(): continue
        write_json(progress,dict(row=i,phase='encode',pid=os.getpid()))
        pre,evaluate,generate,a,r,encoding,n,path=rt.encode(i,hist)
        ref=tuple(torch.tensor(x,dtype=torch.float32) for x in a['scores'])
        gold=a['target_option']
        conditions={k:score(v,gold,str(path)) for k,v in r.items()}
        masks={f'50_{rule}':mask(ref,rule) for rule in RULES}
        memo={}
        for key,kept in masks.items():
            assert kept==[q['kept_indices'] for q in r[key]['retention']]
            memo[tuple(tuple(sorted(x)) for x in kept)]=key
        torch.cuda.synchronize()
        t=time.perf_counter()
        with activation_offload():
            curves=nested(pre,evaluate,lambda k:write_json(progress,dict(row=i,phase='IG',node=k,pid=os.getpid())))
        torch.cuda.synchronize()
        joint_seconds=time.perf_counter()-t
        parity=None
        if args.mode=='smoke':
            values,diag=curves[5]
            with activation_offload(): independent,ind_diag=integrated_gradients(pre,evaluate,steps=5)
            parity=dict(score_exact=all(torch.equal(x,y) for x,y in zip(values,independent)),
                max_abs_error=max(float((x-y).abs().max()) for x,y in zip(values,independent)),
                diagnostics_exact=diag==ind_diag,
                mask_difference={k:sum(len(set(x)^set(y)) for x,y in zip(mask(values,k),mask(independent,k))) for k in RULES})
            if not parity['score_exact']:
                with activation_offload(): repeat,_=integrated_gradients(pre,evaluate,steps=5)
                parity['independent_repeat_max_abs_error']=max(float((x-y).abs().max()) for x,y in zip(independent,repeat))
                parity['independent_repeat_mask_difference']={k:sum(len(set(x)^set(y)) for x,y in zip(mask(independent,k),mask(repeat,k))) for k in RULES}
            write_json(out/'preflight'/f'{i:05d}.json',parity)
            print(f'5-step parity row={i}: {parity}',flush=True)
            # Exact schedule equivalence is separately tested on CPU. GPU may not use deterministic kernels.
            assert all(torch.isfinite(x).all() for x in independent)
        for s,(values,diag) in curves.items():
            assert diag['score_original']==a['score_original'] and diag['score_mean_baseline']==a['score_mean_baseline'],(i,diag,a['score_original'],a['score_mean_baseline'])
            for rule in RULES:
                key=f'{s}_{rule}'; kept=mask(values,rule);masks[key]=kept
                signature=tuple(tuple(sorted(x)) for x in kept)
                previous=memo.get(signature)
                write_json(progress,dict(row=i,phase='generation',condition=key,reuse=previous,pid=os.getpid()))
                if previous:
                    conditions[key]=dict(conditions[previous],source=previous)
                else:
                    conditions[key]=score(generate(kept),gold,'new_generation')
                    memo[signature]=key
        row=rt.rows[i]
        write_json(dest,dict(row_index=i,gold=gold,images=row['images'],input_tokens=n,conditions=conditions,masks=masks,
            scores={str(s):[v.cpu().tolist() for v in x] for s,(x,_) in curves.items()},
            diagnostics={str(s):d for s,(_,d) in curves.items()},reference_diagnostics={k:v for k,v in a.items() if k!='scores'},
            independent_5_exact=parity,history_row_sha256=sha(path),reference_attr_sha256=read(path)['pre_attribution_sha256'],
            encoding_seconds=encoding,joint_10_ig_seconds=joint_seconds))
        print(f'{args.mode} row={i} encoded={encoding:.3f}s joint_ig={joint_seconds:.2f}s independent_5={parity}',flush=True)
    write_json(progress,dict(phase='done',pid=os.getpid()))


def timed(rt,operation):
    cuda=rt.torch.cuda
    cuda.synchronize();cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    result=operation()
    cuda.synchronize()
    return result,dict(seconds=time.perf_counter()-start,peak_allocated_bytes=cuda.max_memory_allocated(),
                       peak_reserved_bytes=cuda.max_memory_reserved())


def benchmark(args,manifest,hist,rt):
    out=args.output
    records=sorted((read(HISTORY/'rows'/f'{i:05d}.json')['conditions']['baseline']['generation']['input_tokens'],i)
                   for i in manifest['plan'])
    chosen=[records[round(q*(len(records)-1))][1] for q in (.05,.25,.45,.55,.75,.95)]
    pre,evaluate,generate,_,_,_,_,_=rt.encode(chosen[0],hist)
    with activation_offload(): warm,_=integrated_gradients(pre,evaluate,steps=1)
    generate(mask(warm,'top50'))
    del pre,warm,evaluate,generate
    for j,i in enumerate(chosen):
        dest=out/'timings'/f'{i:05d}.json'
        if dest.exists():continue
        (pre,evaluate,generate,attr,_,encoding,n,_),enc=timed(rt,lambda:rt.encode(i,hist))
        timings={}
        for s in (1,5,10,50)[j%4:]+(1,5,10,50)[:j%4]:
            def attribute():
                with activation_offload(): return integrated_gradients(pre,evaluate,steps=s)
            (values,d),runtime=timed(rt,attribute)
            if s==50:
                ref=tuple(rt.torch.tensor(x,dtype=rt.torch.float32) for x in attr['scores'])
                masks_match={rule:mask(values,rule)==mask(ref,rule) for rule in RULES}
                max_error=max(float((x.cpu()-y).abs().max()) for x,y in zip(values,ref))
            else: masks_match=max_error=None
            generation={}
            for rule in RULES:
                result,cost=timed(rt,lambda:generate(mask(values,rule)))
                generation[rule]=dict(cost,tokens=sum(len(a['generated_token_ids']) for a in result['attempts']),
                                      final_eos=not result['generation']['budget_exhausted'])
            timings[str(s)]=dict(ig=runtime,backwards=s,generation=generation,masks_match=masks_match,max_error=max_error)
            print(f'timing row={i} steps={s} IG={runtime["seconds"]:.2f}s',flush=True)
        write_json(dest,dict(row_index=i,input_tokens=n,encoding_seconds=encoding,encode_with_validation=enc,timings=timings))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('smoke','run','timing'))
    parser.add_argument('--output',type=Path,default=ROOT/'results/pre-ig-speed-20261118')
    parser.add_argument('--worker',type=int,default=0)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    assert 0<=args.worker<args.workers<=4
    manifest,hist=setup(args.output)
    rt=Runtime()
    write_json(args.output/f'environment-{args.mode}-{args.worker}.json',dict(adapter=rt.adapter.metadata,
        gpu=rt.torch.cuda.get_device_name(),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        command=sys.argv,executable=sys.executable,pid=os.getpid()))
    if args.mode=='timing':benchmark(args,manifest,hist,rt)
    else:run(args,manifest,hist,rt)


if __name__=='__main__': main()

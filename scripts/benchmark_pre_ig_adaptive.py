"""Measure actual adaptive IG on the independently timed rows and their held-out thresholds."""
import argparse
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_pre_ig_speed import (Runtime, activation_offload, integrated_gradients, mask, read, setup, timed, write_json)
from scripts.report_pre_ig_speed import RULES, disagreement

def integrate(pre,evaluate,rule,threshold):
    import torch
    from evaluation.visual_ig import per_image_means
    mean=per_image_means(pre)
    delta=tuple(x.float()-m.float() for x,m in zip(pre,mean))
    def gradient(t):
        points=tuple((m.float()+t*d).detach().requires_grad_(True) for m,d in zip(mean,delta))
        with torch.enable_grad(): value=evaluate(points)
        grads=torch.autograd.grad(value,points)
        assert all(torch.isfinite(g).all() for g in grads)
        return grads
    retained={}
    total={k:[torch.zeros_like(x) for x in delta] for k in (5,10)}
    for k in range(1,11):
        grads=gradient(k/10)
        retained[5*k]=tuple(g.detach().cpu() for g in grads)
        for steps in (5,10):
            if k%(10//steps)==0:
                for v,g in zip(total[steps],grads): v.add_(g)
    def project(total,steps):
        return tuple((x*(g/steps)).sum(-1) for x,g in zip(delta,total))
    a,b=(project(total[k],k) for k in (5,10))
    metric=disagreement({f'5_{rule}':mask(a,rule),f'10_{rule}':mask(b,rule),'lengths':list(map(len,pre))},rule)
    fallback=metric>threshold
    if fallback:
        expanded=[torch.zeros_like(x) for x in delta]
        for k in range(1,51):
            grads=retained.pop(k) if k%5==0 else gradient(k/50)
            for v,g in zip(expanded,grads):v.add_(g.to(v.device))
        b=project(expanded,50)
    return b,metric,fallback

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/pre-ig-speed-20261118')
    parser.add_argument('--force-fallback-sample',action='store_true',
                        help='Pick one frozen held-out-fold predicted fallback per rule; do not pool with representative timings.')
    args=parser.parse_args();out=args.output
    summary=read(out/'summary.json')
    assert summary['n']==summary['expected'] and summary['adaptive']
    manifest,hist=setup(out)
    rt=Runtime()
    write_json(out/'environment-adaptive.json',dict(gpu=rt.torch.cuda.get_device_name(),adapter=rt.adapter.metadata,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),command=sys.argv))
    chosen=[int(p.stem) for p in sorted((out/'timings').glob('*.json'))]
    selection={}
    if args.force_fallback_sample:
        chosen=[]
        for rule in RULES:
            fallback=[r['row_index'] for r in summary['adaptive'][rule]['decisions'] if r['fallback']]
            assert fallback
            # Highest margin above the frozen fold threshold makes a stable triggered case.
            plan=summary['adaptive'][rule]
            thresholds={t['fold']:t['threshold'] for t in plan['thresholds']}
            ranked=sorted((r for r in plan['decisions'] if r['fallback']),
                key=lambda r:(-(r['disagreement']-thresholds[r['fold']]),r['row_index']))
            selection.setdefault(ranked[0]['row_index'],[]).append(rule)
        chosen=sorted(selection)
    assert chosen
    pre,evaluate,*_=rt.encode(chosen[0],hist)
    with activation_offload():integrated_gradients(pre,evaluate,steps=1)
    del pre,evaluate,_
    for i in chosen:
        dest=out/('adaptive_trigger_timings' if args.force_fallback_sample else 'adaptive_timings')/f'{i:05d}.json'
        if dest.exists():continue
        pre,evaluate,generate,attr,_,encode,n,_path=rt.encode(i,hist)
        entries={}
        for rule in selection.get(i,RULES):
            plan=summary['adaptive'][rule]
            d=next(x for x in plan['decisions'] if x['row_index']==i)
            threshold=next(x['threshold'] for x in plan['thresholds'] if x['fold']==d['fold'])
            def run():
                with activation_offload(): return integrate(pre,evaluate,rule,threshold)
            (values,metric,fallback),cost=timed(rt,run)
            parity=None
            if fallback:
                with activation_offload(): direct,_=integrated_gradients(pre,evaluate,steps=50)
                parity=dict(max_abs_error=max(float((a-b).abs().max()) for a,b in zip(values,direct)),
                    mask_difference=sum(len(set(a)^set(b)) for a,b in zip(mask(values,rule),mask(direct,rule))))
            kept=mask(values,rule)
            result,gen=timed(rt,lambda:generate(kept))
            entries[rule]=dict(disagreement=metric,threshold=threshold,fold=d['fold'],fallback=fallback,
                 cached_fallback=d['fallback'],backwards=50 if fallback else 10,ig=cost,generation_cost=gen,
                 result=result,mask=kept,independent_50_parity=parity)
            print(i,rule,'steps',entries[rule]['backwards'],'seconds',round(cost['seconds'],3),flush=True)
        write_json(dest,dict(row_index=i,input_tokens=n,encoding_seconds=encode,rules=entries))
if __name__=='__main__':main()

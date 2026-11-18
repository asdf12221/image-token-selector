"""Test the selected few-step method on the preselected, image-disjoint SpinBench rows."""
import argparse
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.benchmark_pre_ig_adaptive import integrate
from scripts.report_full_preprojector_gold_ig_recovery import paired
from scripts.run_pre_ig_speed import (HISTORY, RULES, Runtime, activation_offload,
    integrated_gradients, mask, read, score, setup, sha, timed, write_json)
from scripts.select_pre_ig_holdout import scene_keys


def recommendation(summary,rule):
    # Predeclared exploratory selection: choose the fastest fixed policy within 1 pp.
    eligible=[r for r in summary['comparisons'] if r['method'] in (f'5_{rule}',f'10_{rule}')
              and r['gain_pp']>=-1.-1e-12]
    fixed=min((int(r['method'].split('_')[0]) for r in eligible),default=50)
    adaptive=summary['adaptive'][rule]
    if fixed==50 and adaptive and adaptive['mean_backwards']<40 and adaptive['comparisons'][0]['gain_pp']>=-1.:
        thresholds=sorted(t['threshold'] for t in adaptive['thresholds'])
        return dict(mode='adaptive',threshold=thresholds[len(thresholds)//2])
    return dict(mode='fixed',steps=fixed)


def gauss8(pre,evaluate):
    import numpy as np
    import torch
    from evaluation.visual_ig import per_image_means
    mean=per_image_means(pre)
    delta=tuple(x.float()-m.float() for x,m in zip(pre,mean))
    total=[torch.zeros_like(d) for d in delta]
    nodes,weights=np.polynomial.legendre.leggauss(8)
    def points(t):
        return tuple((m.float()+t*d).detach().requires_grad_(True) for m,d in zip(mean,delta))
    for n,w in zip(nodes,weights):
        a=points(float((n+1)/2))
        with torch.enable_grad():v=evaluate(a)
        for x,g in zip(total,torch.autograd.grad(v,a)):
            assert torch.isfinite(g).all()
            x.add_(g,alpha=float(w/2))
    with torch.enable_grad(): endpoint=float(evaluate(points(1.)).detach())
    with torch.no_grad():base=float(evaluate(tuple(m.float().expand_as(x) for m,x in zip(mean,pre))))
    values=tuple((d*g).sum(-1) for d,g in zip(delta,total))
    return values,dict(endpoint=endpoint,baseline=base,residual=sum(float(v.sum()) for v in values)-(endpoint-base))

def main():
    from functools import lru_cache
    import hashlib
    from PIL import Image
    from scripts.run_pre_ig_speed import RESOURCE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/pre-ig-speed-20261118')
    parser.add_argument('--exploratory-top10',action='store_true')
    parser.add_argument('--tail',type=int,default=0,help='Start at this plan offset and leave final aggregation to the primary process.')
    args=parser.parse_args()
    out=args.output
    plan=read(out/'holdout_plan.json')
    summary=read(out/'summary.json')
    assert summary['n']==summary['expected'] and len(plan['plan'])==64
    _,hist=setup(out)
    assert hist['dataset_sha256']==plan['dataset_sha256']
    recommendations={rule:recommendation(summary,rule) for rule in RULES}
    # Trigger quadrature only on a predeclared meaningful exploratory point loss.
    gauss_rules={rule for rule in RULES if next(
        r for r in summary['comparisons'] if r['method']==f'10_{rule}')['gain_pp']<=-3.}
    if args.exploratory_top10:
        recommendations={rule:dict(mode='fixed',steps=10) for rule in RULES}
        gauss_rules=set()
    verification=dict(n=len(plan['plan']),recommendations=recommendations,gauss_rules=sorted(gauss_rules),
                      holdout_sha256=sha(out/'holdout_plan.json'))
    dest=out/('holdout-top10-exploratory' if args.exploratory_top10 else 'holdout')
    if (dest/'manifest.json').exists():assert read(dest/'manifest.json')==verification
    else:write_json(dest/'manifest.json',verification)
    active=[rule for rule,rec in recommendations.items() if rec.get('steps')!=50 or rule in gauss_rules]
    if not active:
        write_json(dest/'summary.json',dict(status='no_few_step_configuration_selected',**verification))
        return
    rt=Runtime()
    @lru_cache(None)
    def image_hash(rel):
        with Image.open(RESOURCE/'datasets/SpinBench'/rel) as im:
            a=im.convert('RGB');return hashlib.sha256(str(a.size).encode()+a.tobytes()).hexdigest()
    records=[]
    for i in plan['plan'][args.tail:]:
        path=dest/'rows'/f'{i:05d}.json'
        if path.exists():records.append(read(path));continue
        pre,evaluate,generate,attr,refs,encoding,n,refpath=rt.encode(i,hist)
        gold=attr['target_option']
        entries={}; numeric={}; cache={}
        def evaluate_config(rule,rec):
            key=repr(rec) if rec['mode']!='adaptive' else repr((rule,rec))
            if key not in cache:
                with activation_offload():
                    if rec['mode']=='adaptive':
                        values,metric,did_extend=integrate(pre,evaluate,rule,rec['threshold'])
                        diag=dict(disagreement=metric,backwards=50 if did_extend else 10)
                    elif rec['mode']=='gauss8':
                        values,diag=gauss8(pre,evaluate)
                        assert diag['endpoint']==attr['score_original'] and diag['baseline']==attr['score_mean_baseline']
                    else:
                        values,diag=integrated_gradients(pre,evaluate,steps=rec['steps'])
                        assert diag['score_original']==attr['score_original'] and diag['score_mean_baseline']==attr['score_mean_baseline']
                cache[key]=values,diag
            return cache[key]
        configs={}
        for rule in active:
            entries[f'50_{rule}']=score(refs[f'50_{rule}'],gold,str(refpath))
            rec=recommendations[rule]
            if rec.get('steps')!=50:configs[f'verified_{rule}']=(rule,rec)
            if rule in gauss_rules:configs[f'gauss8_{rule}']=(rule,dict(mode='gauss8'))
        generated={}
        for key,(rule,config) in configs.items():
            values,diag=evaluate_config(rule,config)
            kept=mask(values,rule)
            signature=tuple(tuple(sorted(x)) for x in kept)
            ref_key=next((k for k in entries if k.startswith('50_') and signature==tuple(
                tuple(sorted(x['kept_indices'])) for x in entries[k]['retention'])),None)
            if ref_key: entries[key]=dict(entries[ref_key],source=ref_key)
            elif signature in generated:entries[key]=dict(entries[generated[signature]],source=generated[signature])
            else:
                entries[key]=score(generate(kept),gold,'new_generation')
                generated[signature]=key
            numeric[key]=dict(diagnostics=diag,mask=kept)
        row=rt.rows[i]
        result=dict(row_index=i,conditions=entries,numeric=numeric,input_tokens=n,
                    image_hashes=[image_hash(x) for x in row['images']],scene_hints=scene_keys(row['metadata']))
        write_json(path,result);records.append(result)
        print(f'Holdout {len(records)}/{len(plan["plan"])} row {i}',flush=True)
    if args.tail:return
    comparisons=[paired(records,k,f'50_{k.split("_",1)[1]}') for k in records[0]['conditions'] if not k.startswith('50_')]
    write_json(dest/'summary.json',dict(status='complete',**verification,comparisons=comparisons))

if __name__=='__main__':main()

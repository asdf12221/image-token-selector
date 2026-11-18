"""Summarize few-step pre-projector IG; calibrate fallback on disjoint image groups."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_pre_ig_speed import HISTORY, RESOURCE, RULES, STEPS, read, sha
from scripts.report_full_preprojector_gold_ig_recovery import paired, components, write_json
from scripts.select_pre_ig_holdout import scene_keys

def jaccard(a,b):
    a,b=set(a),set(b)
    return len(a&b)/len(a|b) if a|b else 1.

def disagreement(masks,rule):
    if rule=='top50':
        return max(1-jaccard(x,y) for x,y in zip(masks['5_top50'],masks['10_top50']))
    return max(len(set(x)^set(y))/n for x,y,n in zip(masks['5_positive'],masks['10_positive'],masks['lengths']))

def quantiles(values):
    import numpy as np
    return dict(zip(('p05','median','p95'),map(float,np.quantile(values,[.05,.5,.95])))) if values else None

def fallback(records,rule):
    import numpy as np
    labels=components(records)
    groups=sorted(set(labels))
    rng=np.random.default_rng(20261118)
    folds={int(k):i%5 for i,k in enumerate(rng.permutation(groups))}
    values=np.array([disagreement(r['masks'],rule) for r in records])
    fold=np.array([folds[k] for k in labels])
    lo=f'10_{rule}'; hi=f'50_{rule}'; key=f'adaptive_{rule}'
    c10=np.array([r['conditions'][lo]['terminal_correct'] for r in records])
    c50=np.array([r['conditions'][hi]['terminal_correct'] for r in records])
    choices=[]; thresholds=[]; misses=[]; mask_misses=[]
    for f in range(5):
        tr=fold!=f; te=fold==f
        if not te.any() or not tr.any(): continue
        candidates=sorted({-1.,1.,*values[tr]})
        # Fixed exploratory criterion: minimize fallback while losing no more than
        # one percentage point to 50 steps on the calibration groups.
        ok=[t for t in candidates if np.where(values[tr]>t,c50[tr],c10[tr]).mean()+.01+1e-12>=c50[tr].mean()]
        threshold=max(ok)
        thresholds.append(dict(fold=f,threshold=float(threshold),calibration_n=int(tr.sum()),validation_n=int(te.sum())))
        for i in np.flatnonzero(te):
            use50=bool(values[i]>threshold)
            rec=records[i]
            rec['conditions'][key]=rec['conditions'][hi if use50 else lo]
            if not use50 and c50[i] and not c10[i]: misses.append(rec['row_index'])
            masks=rec['masks']
            def against50(k):
                pairs=zip(masks[f'{k}_{rule}'],masks[f'50_{rule}'],masks['lengths'])
                if rule=='top50':return max(1-jaccard(a,b) for a,b,n in pairs)
                return max(len(set(a)^set(b))/n for a,b,n in pairs)
            d5=against50(5); d10=against50(10)
            # Flag retained rows where both masks differ substantially from the 50-node mask.
            cut=.25 if rule=='top50' else .15
            if not use50 and d5>=cut and d10>=cut:
                mask_misses.append(dict(row_index=rec['row_index'],disagreement_5_vs_50=d5,
                                        disagreement_10_vs_50=d10,cut=cut))
            choices.append(dict(row_index=rec['row_index'],fold=f,disagreement=float(values[i]),fallback=use50))
    if len(choices)!=len(records):return None
    r=sum(c['fallback'] for c in choices)/len(choices)
    return dict(thresholds=thresholds,decisions=choices,fallback_fraction=r,mean_backwards=10+40*r,
        loss_miss_rows=misses,mask_misses=mask_misses,comparisons=[paired(records,key,hi),paired(records,key,lo)])

def main():
    from PIL import Image
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/pre-ig-speed-20261118')
    args=parser.parse_args();out=args.output
    m=read(out/'manifest.json')
    dataset=[json.loads(line) for line in (RESOURCE/'datasets/SpinBench/test.jsonl').read_text().splitlines()]
    @lru_cache(None)
    def image_hash(rel):
        with Image.open(RESOURCE/'datasets/SpinBench'/rel) as im:
            im=im.convert('RGB')
            return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
    records=[]; metrics=[]
    for i in m['plan']:
        p=out/'rows'/f'{i:05d}.json'
        if not p.exists():continue
        r=read(p); assert r['row_index']==i
        path=HISTORY/'attributions'/f'{i:05d}.json';assert sha(path)==r['reference_attr_sha256']
        ref=read(path)['scores']; counts=list(map(len,ref));r['masks']['lengths']=counts
        r['image_hashes']=list(map(image_hash,r['images']));r['scene_hints']=scene_keys(dataset[i]['metadata'])
        records.append(r)
        for s in STEPS:
            approx=r['scores'][str(s)]
            for j,(x,y) in enumerate(zip(approx,ref)):
                assert len(x)==len(y)
                flipped=[(a>0)!=(b>0) for a,b in zip(x,y)]
                mass=sum(map(abs,y))
                metrics.append(dict(row_index=i,image=j,steps=s,
                    jaccard=jaccard(r['masks'][f'{s}_top50'][j],r['masks']['50_top50'][j]),
                    flip_rate=sum(flipped)/len(x),flip_mass=sum(abs(b) for b,f in zip(y,flipped) if f)/mass if mass else None))
    n=len(records)
    if not n: return
    comparisons=[paired(records,f'{s}_{rule}',f'50_{rule}') for rule in RULES for s in STEPS]
    counts={}
    for key in records[0]['conditions']:
        values=[r['conditions'][key] for r in records]
        counts[key]=dict(correct=sum(v['terminal_correct'] for v in values),n=n,
            unresolved=sum(v['terminal_letter'] is None for v in values),
            non_eos=sum(v['generation']['budget_exhausted'] for v in values))
    mask_summary={s:{k:quantiles([z[k] for z in metrics if z['steps']==s and z[k] is not None])
                     for k in ('jaccard','flip_rate','flip_mass')} for s in STEPS}
    residuals={s:quantiles([abs((r['diagnostics'][str(s)] if s!=50 else r['reference_diagnostics'])['completeness_residual'])
                           for r in records]) for s in (*STEPS,50)}
    adaptive={rule:fallback(records,rule) for rule in RULES} if n==len(m['plan']) else {}
    timing=[read(p) for p in sorted((out/'timings').glob('*.json'))]
    timing_summary={s:dict(ig_seconds=quantiles([r['timings'][str(s)]['ig']['seconds'] for r in timing]),
        paired_ig_speedup=quantiles([r['timings']['50']['ig']['seconds']/r['timings'][str(s)]['ig']['seconds'] for r in timing]),
        peak_allocated_bytes=max(r['timings'][str(s)]['ig']['peak_allocated_bytes'] for r in timing),
        generation_seconds={rule:quantiles([r['timings'][str(s)]['generation'][rule]['seconds'] for r in timing]) for rule in RULES})
        for s in (*STEPS,50)} if timing else {}
    adaptive_timing=[read(p) for p in sorted((out/'adaptive_timings').glob('*.json'))]
    adaptive_time={rule:dict(seconds=quantiles([r['rules'][rule]['ig']['seconds'] for r in adaptive_timing]),
        average_backwards=sum(r['rules'][rule]['backwards'] for r in adaptive_timing)/len(adaptive_timing),
        fallback_decision_changes=sum(r['rules'][rule]['fallback']!=r['rules'][rule]['cached_fallback'] for r in adaptive_timing))
        for rule in RULES} if adaptive_timing else {}
    triggered=[dict(row_index=r['row_index'],rule=rule,backwards=v['backwards'],
                     ig=v['ig'],parity=v['independent_50_parity'])
               for p in sorted((out/'adaptive_trigger_timings').glob('*.json'))
               for r in [read(p)] for rule,v in r['rules'].items()]
    holdouts={k:read(out/k/'summary.json') for k in ('holdout','holdout-top10-exploratory')
              if (out/k/'summary.json').exists()}
    if len(holdouts)==2:
        gauss_rows={int(p.stem):read(p) for p in (out/'holdout/rows').glob('*.json')}
        fixed_rows={int(p.stem):read(p) for p in (out/'holdout-top10-exploratory/rows').glob('*.json')}
        if gauss_rows and set(gauss_rows)==set(fixed_rows):
            matched=[]
            for i in sorted(gauss_rows):
                r,q=gauss_rows[i],fixed_rows[i]
                assert (r['image_hashes'],r['scene_hints'])==(q['image_hashes'],q['scene_hints'])
                matched.append(dict(r,conditions={**r['conditions'],**q['conditions']}))
            if all('gauss8_positive' in r['conditions'] and 'verified_positive' in r['conditions'] for r in matched):
                holdouts['gauss_vs_fixed_10']=dict(comparisons=[paired(matched,'gauss8_positive','verified_positive')])
    write_json(out/'mask_metrics.json',metrics)
    write_json(out/'summary.json',dict(n=n,expected=len(m['plan']),counts=counts,comparisons=comparisons,
        mask_summary=mask_summary,zero_mass_images={s:sum(v['steps']==s and v['flip_mass'] is None for v in metrics) for s in STEPS},
        absolute_completeness_residual=residuals,adaptive=adaptive,timing_n=len(timing),timing=timing_summary,
        adaptive_timing_n=len(adaptive_timing),adaptive_timing=adaptive_time,
        adaptive_trigger_timing=triggered,holdouts=holdouts,
        gpu_preflight=[read(p) for p in sorted((out/'preflight').glob('*.json'))]))
    lines=['# Projector 前 Gold-IG 步数对照', '',
           f'完成 **{n}/{len(m["plan"])}** 题；独立计时 {len(timing)} 题，自适应实测 {len(adaptive_timing)} 题。',
           '全部条件使用正确选项计算归因（oracle）；严格末尾答案计分。', '',
           '| 条件 | 正确 / 总数 | 准确率 | 对同规则 50 步 / pp | 场景簇 95% CI / pp | 救回 / 损失 | 无明确选择 | 未 EOS |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    by_name={r['method']:r for r in comparisons}
    for key in ('baseline',*(f'{s}_{rule}' for rule in RULES for s in (*STEPS,50))):
        v=counts[key]; r=by_name.get(key)
        gain=f'{r["gain_pp"]:+.2f}' if r else '—'
        ci=('[%+.2f, %+.2f]'%tuple(r['ci95_pp'])) if r and r['ci95_pp'] else '—'
        changes=f'{r["gained"]} / {r["lost"]}' if r else '—'
        y=v['correct']
        lines.append(f'| {key} | {y}/{n} | {100*y/n:.2f}% | {gain} | {ci} | {changes} | {v["unresolved"]} | {v["non_eos"]} |')
    lines+=['', '| 步数 | top50 Jaccard 中位数 [P05, P95] | 正值翻号率 | 翻号位置的 50 步绝对归因占比 | 绝对完整性残差中位数 |',
             '|---:|---:|---:|---:|---:|']
    def format_range(d):
        return f'{d["median"]:.3f} [{d["p05"]:.3f}, {d["p95"]:.3f}]' if d else '—'
    for s,v in mask_summary.items():
        lines.append(f'| {s} | {format_range(v["jaccard"])} | {format_range(v["flip_rate"])} | {format_range(v["flip_mass"])} | {residuals[s]["median"]:.3f} |')
    if timing:
        lines+=['','| 步数 | 独立 IG 秒数 | 对同题 50 步加速倍数 | IG 峰值显存 GiB | top50 生成中位秒数 | 正值生成中位秒数 |',
                '|---:|---:|---:|---:|---:|---:|']
        for s,v in timing_summary.items():
            lines.append(f'| {s} | {format_range(v["ig_seconds"])} | {format_range(v["paired_ig_speedup"])} | {v["peak_allocated_bytes"]/2**30:.2f} | {v["generation_seconds"]["top50"]["median"]:.2f} | {v["generation_seconds"]["positive"]["median"]:.2f} |')
        lines+=['', f'视觉编码中位数 {quantiles([r["encoding_seconds"] for r in timing])["median"]:.3f} 秒；加速倍数只度量 IG。']
    if adaptive:
        lines+=['','回退规则按共享图片／已知场景分组做五折离线验证：']
        for rule,v in adaptive.items():
            if not v:continue
            p=v['comparisons'][0]
            lines.append(f'- {rule}：平均 {v["mean_backwards"]:.2f} 次反传，准确率 {p["accuracy"]*100:.2f}%，对 50 步 {p["gain_pp"]:+.2f} pp；漏掉 {len(v["loss_miss_rows"])} 道 50 步能救回的题；另有 {len(v["mask_misses"])} 题未回退，但 5/10 步掩码都明显偏离 50 步。')
            if rule in adaptive_time:
                a=adaptive_time[rule]
                lines.append(f'  实跑 IG 中位数 {a["seconds"]["median"]:.2f} 秒，平均 {a["average_backwards"]:.2f} 次反传；与离线回退决定不同 {a["fallback_decision_changes"]} 题。')
    if triggered:
        lines+=['','另选预计会触发补算的题，单独记录（不混入前述六题）：']
        for rec in triggered:
            parity=rec['parity']
            diff=f'；同题独立 50 步最大分差 {parity["max_abs_error"]:.5f}，掩码不同 {parity["mask_difference"]} 个 token' if parity else ''
            lines.append(f'- {rec["rule"]}，row {rec["row_index"]}：实际反传 {rec["backwards"]} 次，IG {rec["ig"]["seconds"]:.2f} 秒{diff}。')
    if holdouts:
        lines+=['','独立留出复核：']
        for k,h in holdouts.items():
            for v in h.get('comparisons',[]):
                lines.append(f'- {k} / {v["method"]}：{v["accuracy"]*100:.2f}% vs {v["reference"]} {v["reference_accuracy"]*100:.2f}%，差 {v["gain_pp"]:+.2f} pp；区间 {v["ci95_pp"]}。')
            if not h.get('comparisons'):
                lines.append(f'- {k}：{h["status"]}。')
    lines+=['', '逐题回答与分数在 rows/；速度明细在 timings/ 和 adaptive_timings/；掩码分布和配对区间见 summary.json。']
    if (out/'ig_speed_accuracy.png').exists():lines+=['', '[准确率与实测时间](ig_speed_accuracy.png)']
    report=out/'report.md'
    import os
    tmp=report.with_suffix(f'.md.{os.getpid()}.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(report)
    print(f'Coverage {n}/{len(m["plan"])}; timings {len(timing)}')
    for key,stats in counts.items(): print(key,stats, f'{100*stats["correct"]/n:.2f}%')
    for rule, a in adaptive.items():
        if a: print(rule, a['mean_backwards'],a['comparisons'])

if __name__=='__main__':main()

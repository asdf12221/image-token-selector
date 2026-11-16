"""Audit paired coverage and rank shuffle damage with shared-scene bootstrap."""
import argparse
from collections import defaultdict
import csv
import hashlib
import html
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_visual_ig_ablation import write_json


def components(records):
    parents=list(range(len(records)))
    def find(a):
        while parents[a]!=a:parents[a]=parents[parents[a]];a=parents[a]
        return a
    seen={}
    for i,r in enumerate(records):
        keys=['image:'+x for x in r['image_hashes']]+['scene:'+x for x in r['scene_hints']]
        if r.get('analysis_cluster')is not None:keys.append('global:'+str(r['analysis_cluster']))
        for key in keys:
            if key in seen:parents[find(i)]=find(seen[key])
            else:seen[key]=i
    return [find(i)for i in range(len(records))]


def group_stats(records,seeds,metric='accuracy',reps=2000):
    import numpy as np
    b=np.array([r['conditions']['baseline']['metrics'][metric]for r in records],dtype=float)
    s=np.array([[r['conditions'][f'shuffle_{seed}']['metrics'][metric]for seed in seeds]for r in records],dtype=float)
    differences=b[:,None]-s
    labels=components(records);unique=sorted(set(labels));aggregated=[];sizes=[]
    for c in unique:
        indices=[i for i,v in enumerate(labels)if v==c]
        aggregated.append(differences[indices].mean(axis=1).sum());sizes.append(len(indices))
    values=np.array(aggregated);sizes=np.array(sizes)
    if len(unique)>1:
        rng=np.random.default_rng(20261116)
        draws=rng.integers(0,len(unique),(reps,len(unique)))
        boot=values[draws].sum(axis=1)/sizes[draws].sum(axis=1)
        ci=np.quantile(boot,[.025,.975]).tolist()
    else:ci=None
    # The CI conditions on three fixed seeds; variability across those seeds is shown separately.
    clean=[r for r in records if not any(v['generation']['budget_exhausted']for v in r['conditions'].values())]
    binary=bool(((b==0)|(b==1)).all()and((s==0)|(s==1)).all())
    gain=np.maximum(s-b[:,None],0).mean(axis=0)
    loss=np.maximum(b[:,None]-s,0).mean(axis=0)
    bt=np.array([r['conditions']['baseline']['generation']['budget_exhausted']for r in records],dtype=bool)
    st=np.array([[r['conditions'][f'shuffle_{seed}']['generation']['budget_exhausted']for seed in seeds]for r in records],dtype=bool)
    # Keep every question; bound the possible loss if exhausted generations were completed arbitrarily.
    truncation_bounds=[100*(np.where(bt,0,b)[:,None]-np.where(st,1,s)).mean(),
                       100*(np.where(bt,1,b)[:,None]-np.where(st,0,s)).mean()]
    return dict(n=len(records),metric=metric,clusters=len(unique),baseline=float(b.mean()),
        shuffle_mean=float(s.mean()),shuffle_by_seed={str(seed):float(s[:,j].mean())for j,seed in enumerate(seeds)},
        loss_pp=float(100*differences.mean()),loss_by_seed_pp={str(seed):float(100*differences[:,j].mean())for j,seed in enumerate(seeds)},
        loss_ci95_pp=[100*x for x in ci]if ci else None,
        baseline_correct_lost_fraction=float(loss.mean()/b.mean())if binary and b.mean()>0 else None,
        rescued_questions_by_seed=[int(round(x*len(records)))for x in gain]if binary else None,
        harmed_questions_by_seed=[int(round(x*len(records)))for x in loss]if binary else None,
        truncated_rows=len(records)-len(clean),
        loss_bounds_if_truncated_outputs_resolved_pp=[float(x)for x in truncation_bounds],
        seed_effect_same_direction=bool((differences.mean(axis=0)>0).all()),
        clean_loss_pp=float(100*sum(r['conditions']['baseline']['metrics'][metric]-sum(r['conditions'][f'shuffle_{seed}']['metrics'][metric]for seed in seeds)/len(seeds)for r in clean)/len(clean))if clean else None)


def read_phase(out,phase,require_complete=False):
    manifest=json.loads((out/'manifest.json').read_text());plan=json.loads((out/f'{phase}_plan.json').read_text())
    grouped=defaultdict(list);missing=[];parity=[];n_conditions=1+len(manifest['shuffle_seeds'])
    for item in plan:
        p=out/'rows'/item['task']/f'{item["row_index"]:06d}.json'
        if not p.exists():missing.append(item);continue
        r=json.loads(p.read_text());assert r['phase']==phase and r['group_id']==item['group_id']
        assert len(r['conditions'])==n_conditions
        for c,v in r['conditions'].items():
            assert v['attempts'][-1]['prediction']==v['prediction']
            assert len(v['attempts'][-1]['generated_token_ids'])==v['generation']['generated_tokens']
            if c!='baseline':assert all(x['inverse_recovers_original_exactly']for x in v['permutation_checks'])
        if r['native_vs_full_feature_parity']:
            assert r['native_vs_full_feature_parity']['passed'];parity.append(dict(task=r['task'],row_index=r['row_index']))
        grouped[r['group_id']].append(r)
    if require_complete:assert not missing,f'{len(missing)} missing paired questions'
    # Build components across every sampled stratum, so indirect shared-image links are retained.
    per_task=defaultdict(list)
    for records in grouped.values():per_task[records[0]['task']].extend(records)
    for task,records in per_task.items():
        for r,label in zip(records,components(records)):r['analysis_cluster']=task+':'+str(label)
    results=[]
    expected=defaultdict(int)
    for item in plan:expected[item['group_id']]+=1
    for gid,records in grouped.items():
        for metric in records[0]['conditions']['baseline']['metrics']:
            result=dict(group_id=gid,task=records[0]['task'],stratum=records[0]['stratum'],
                expected=expected[gid],complete=len(records)==expected[gid],**group_stats(records,manifest['shuffle_seeds'],metric))
            results.append(result)
        if records[0]['task']=='mmvp':
            pairs=defaultdict(list)
            for r in records:pairs[r['question_id']].append(r)
            combined=[]
            for pair in pairs.values():
                if len(pair)!=2:continue
                synthetic=dict(pair[0]);synthetic['conditions']={}
                synthetic['image_hashes']=list({x for r in pair for x in r['image_hashes']})
                for c in pair[0]['conditions']:
                    correct=all(r['conditions'][c]['metrics']['accuracy']for r in pair)
                    exhausted=any(r['conditions'][c]['generation']['budget_exhausted']for r in pair)
                    synthetic['conditions'][c]=dict(metrics={'pair_accuracy':float(correct)},generation={'budget_exhausted':exhausted})
                combined.append(synthetic)
            if combined:
                results.append(dict(group_id=gid,task='mmvp',stratum=records[0]['stratum'],expected=expected[gid]//2,
                    complete=len(combined)*2==expected[gid],**group_stats(combined,manifest['shuffle_seeds'],'pair_accuracy')))
    results.sort(key=lambda r:(r['metric']!='accuracy',-r['loss_pp']))
    return dict(phase=phase,complete=not missing,expected=len(plan),completed=sum(map(len,grouped.values())),
                outputs=sum(map(len,grouped.values()))*n_conditions,missing=len(missing),native_parity_checks=parity,groups=results),grouped


def report(args):
    out=args.output
    result,grouped=read_phase(out,args.phase,args.require_complete)
    manifest=json.loads((out/'manifest.json').read_text())
    for s,digest in manifest['sources'].items():assert hashlib.sha256((ROOT/s).read_bytes()).hexdigest()==digest,s
    write_json(out/f'{args.phase}_summary.json',result)
    records=result['groups']
    fields=['task','stratum','metric','n','expected','complete','clusters','baseline','shuffle_mean','loss_pp','loss_ci95_pp','baseline_correct_lost_fraction','truncated_rows','seed_effect_same_direction']
    with (out/f'{args.phase}_ranking.csv').open('w')as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in records:writer.writerow({k:r[k]for k in fields})
    lines=[f'# Image token 打乱：{args.phase} 阶段','',
        f'完成 {result["completed"]}/{result["expected"]} 道题、{result["outputs"]} 条配对输出。'+('该阶段完整。'if result['complete']else'当前为部分结果，不能据此给出最终排名。'),'',
        '损失 = 原始顺序准确率 − 三个打乱种子的平均准确率，正值表示打乱造成退步。95% CI 按共享图片/已知场景连通分量配对 bootstrap，条件于三个固定种子；另列各随机种子结果。不同类型评分和猜测概率不同，不能把排名当作任务难度排名。','',
        '| Benchmark | 任务 | 指标 | N | 场景簇 | 原始 | 打乱均值 | 损失 / pp | 95% CI / pp | 三种子同向损失 | 截断题数 |',
        '|---|---|---|---:|---:|---:|---:|---:|---|---|---:|']
    for r in records:
        ci=r['loss_ci95_pp'];citext=f'[{ci[0]:+.2f}, {ci[1]:+.2f}]'if ci else'单簇，无法估计'
        lines.append(f'| {r["task"]} | {r["stratum"]} | {r["metric"]} | {r["n"]} | {r["clusters"]} | {100*r["baseline"]:.2f}% | {100*r["shuffle_mean"]:.2f}% | {r["loss_pp"]:+.2f} | {citext} | {r["seed_effect_same_direction"]} | {r["truncated_rows"]} |')
    lines.extend(['','注意：这是任务分层抽样的干预实验，不是任何 benchmark 的全量官方榜单分数。3DSR 使用每个 qid 的首个规范题目，报告逐题分数而非 circular 指标。SSI exact 与 pairwise、Multihop MCQ 与 Acc@50IoU 分开报告。低基线、少场景或宽 CI 的条目不支持“对打乱不敏感”的结论。'])
    (out/f'{args.phase}_ranking.md').write_text('\n'.join(lines)+'\n')
    css='body{font:15px system-ui;margin:24px}table{border-collapse:collapse;width:100%}th,td{padding:9px;border-bottom:1px solid #ddd;text-align:right}th{cursor:pointer;position:sticky;top:0;background:#eee}td:nth-child(-n+3){text-align:left}.loss{color:#b21}input{padding:9px;width:500px}small{color:#555}'
    parts=[f'<!doctype html><meta charset="utf-8"><title>Image token shuffle — {args.phase}</title><style>{css}</style>',
        f'<h1>Image token shuffle：{args.phase}</h1><p>完成 {result["completed"]}/{result["expected"]} 题；三个打乱种子。正损失表示准确率下降。</p>',
        '<p>95% CI 按共享图片/已知场景聚类；条件于固定三个种子。抽样实验，不是全量官方榜单。点击表头排序，输入文字筛选。</p>',
        '<input id="search" placeholder="筛选 benchmark、任务或指标"><p><a href="screen_ranking.csv">Screen CSV</a> · <a href="confirm_ranking.html">确认阶段</a></p><table id="scores"><thead><tr>']
    headers=['Benchmark','Task','Metric','N','Clusters','Baseline %','Shuffle mean %','Loss pp','CI low','CI high','Seed losses pp','Truncated']
    parts.extend('<th>'+h+'</th>'for h in headers);parts.append('</tr></thead><tbody>')
    for r in records:
        ci=r['loss_ci95_pp']or[None,None]
        cells=[r['task'],r['stratum'],r['metric'],r['n'],r['clusters'],f'{100*r["baseline"]:.2f}',f'{100*r["shuffle_mean"]:.2f}',f'{r["loss_pp"]:+.2f}',
               f'{ci[0]:+.2f}'if ci[0]is not None else'NA',f'{ci[1]:+.2f}'if ci[1]is not None else'NA',', '.join(f'{v:+.2f}'for v in r['loss_by_seed_pp'].values()),r['truncated_rows']]
        parts.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>'for v in cells)+'</tr>')
    parts.append('''</tbody></table><script>
const table=document.querySelector('#scores'),body=table.tBodies[0];
document.querySelector('#search').addEventListener('input',e=>{let q=e.target.value.toLowerCase();Array.from(body.rows).forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q));});
table.querySelectorAll('th').forEach((th,i)=>th.onclick=()=>{let asc=th.dataset.asc!=='true';th.dataset.asc=asc;Array.from(body.rows).sort((a,b)=>{let x=a.cells[i].textContent,y=b.cells[i].textContent;let nx=Number(x),ny=Number(y);return (Number.isFinite(nx)&&Number.isFinite(ny)?nx-ny:x.localeCompare(y))*(asc?1:-1);}).forEach(r=>body.appendChild(r));});
</script>''')
    (out/f'{args.phase}_ranking.html').write_text('\n'.join(parts))
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        primary=[r for r in records if r['metric']=='accuracy'and r['complete']][:25]
        if primary:
            primary=primary[::-1];fig,ax=plt.subplots(figsize=(13,11))
            labels=[r['task']+' / '+r['stratum']for r in primary]
            xs=[r['loss_pp']for r in primary]
            ax.barh(labels,xs,color=['#b34747'if x>0 else'#3f7c85'for x in xs],alpha=.8)
            for j,r in enumerate(primary):
                if r['loss_ci95_pp']:
                    lo,hi=r['loss_ci95_pp'];ax.plot([lo,hi],[j,j],color='black',linewidth=1);ax.plot([lo,hi],[j,j],'|',color='black')
            ax.axvline(0,color='grey',linewidth=.8);ax.set_xlabel('Accuracy loss after image-token shuffle (percentage points)')
            ax.set_title(f'{args.phase}: largest estimated losses; three fixed shuffles; clustered 95% CI')
            ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(out/f'{args.phase}_top_losses.png',dpi=180);fig.savefig(out/f'{args.phase}_top_losses.pdf');plt.close(fig)
    print(json.dumps({k:v for k,v in result.items()if k!='groups'},ensure_ascii=False),flush=True)
    for r in [r for r in records if r['metric']=='accuracy'][:12]:
        print(r['task'],r['stratum'],r['n'],f'{100*r["baseline"]:.2f} -> {100*r["shuffle_mean"]:.2f}',f'loss {r["loss_pp"]:.2f}',r['loss_ci95_pp'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['screen','confirm'],default='screen');p.add_argument('--require-complete',action='store_true');p.add_argument('--plot',action='store_true')
    report(p.parse_args())

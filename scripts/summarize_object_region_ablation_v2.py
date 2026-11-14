"""Independently audit object-region masks and compare paired SpinBench results."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.visual_regions_v2 import (CONDITIONS,sha256,write_json,random_indices,
    ranked_indices,region_token_map)
from scripts.run_object_region_ablation_v2 import BASELINE,IG_CACHE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--require-complete',action='store_true')
    p.add_argument('--verify-features',action='store_true')
    args=p.parse_args();root=args.output
    from evaluation.protocols import load_rows,score
    rows=load_rows('spinbench')
    manifest=json.loads((root/'manifest.json').read_text())
    if manifest.get('warm_start_sha256'):
        assert sha256(root/'warm_start.json')==manifest['warm_start_sha256']
        warm=json.loads((root/'warm_start.json').read_text())
        for item in warm['selections']:
            reused=root/'rows'/f'{item["row_index"]:05d}'
            assert sha256(reused/'selection.json')==item['selection_sha256']
            assert sha256(reused/'trace.json')==item['trace_sha256']
    assert sha256(BASELINE)==manifest['baseline_sha256']
    assert sha256(ROOT/'datasets/SpinBench/test.jsonl')==manifest['dataset_sha256']
    baseline={r['row_index']:r for r in map(json.loads,BASELINE.read_text().splitlines())}
    results=[]
    for i in manifest['indices']:
        folder=root/'rows'/f'{i:05d}';path=folder/'result.json'
        if not path.exists():
            continue
        r=json.loads(path.read_text());assert r['row_index']==i
        assert sha256(folder/'selection.json')==r['selection_sha256']
        assert sha256(folder/'mapping.json')==r['mapping_sha256']
        assert sha256(folder/'tokens.pt')==r['tokens_sha256']
        selection=json.loads((folder/'selection.json').read_text())
        assert selection['label_access'] is False
        assert sha256(folder/'trace.json')==selection['trace_sha256']
        mappings=json.loads((folder/'mapping.json').read_text())['images']
        assert len(mappings)==len(rows[i]['images'])
        assert r['localization_status']==selection['status']
        confirmed=selection['status']=='confirmed'
        ig={}
        for t in ['model','gold']:
            cache=IG_CACHE/t/f'{i:05d}.json';assert sha256(cache)==r['ig_sha256'][t]
            ig[t]=json.loads(cache.read_text())
        pred={v['condition']:v for v in r['predictions']}
        assert len(pred)==len(r['predictions'])==len(CONDITIONS) and set(pred)==set(CONDITIONS)
        assert r['visual_tokens']==sum(m['tokens'] for m in mappings)
        assert r['retained_tokens']==sum(m['retained'] for m in mappings)
        for j,m in enumerate(mappings):
            n,k=m['tokens'],m['retained']
            if confirmed:
                selected=selection['images'][j]
                assert selected['confirmed'] and selected['reviews']>=1
                assert selected['sha256']==sha256(selected['path'])
                grid=m['image_grid_thw'];merge=grid[1]//m['merged_grid_hw'][0]
                reconstructed=region_token_map(grid,merge,selected['original_size'],selected['objects'])
                for field in ['tokens','retained','kept_indices','token_boxes_xyxy','merged_grid_hw']:
                    assert m[field]==reconstructed[field]
            else:
                assert k==n and m['kept_indices']==list(range(n))
            assert m['kept_input_positions']==[m['input_positions'][q] for q in m['kept_indices']]
            for condition,v in pred.items():
                check=v['checks'][j]
                if condition=='full' or not confirmed:
                    expected=list(range(n))
                elif condition=='region':
                    expected=m['kept_indices']
                elif condition=='random_matched':
                    expected=random_indices(n,k,i,j)
                else:
                    expected=ranked_indices(ig[condition.split('_')[0]]['scores'][j],k)
                assert check['kept_indices']==expected and check['tokens']==n
                assert check['retained']==len(expected)
                assert check['retained_unchanged'] and check['others_equal_original_mean']
        for v in pred.values():
            assert v['score']==score('spinbench',rows[i],v['prediction'])
            assert v['label_informed_control']==(v['condition']=='gold_ig_matched')
        if args.verify_features:
            import torch
            tensors=torch.load(folder/'tokens.pt',map_location='cpu',weights_only=True)
            assert len(tensors)==len(mappings)
            for tensor,m in zip(tensors,mappings):
                x=tensor['original_features'];assert len(x)==m['tokens'] and x.ndim==2
                assert tensor['kept_indices'].tolist()==m['kept_indices']
                assert torch.equal(tensor['kept_features'],x[tensor['kept_indices']])
                assert torch.equal(tensor['mean'],x.float().mean(0).to(x.dtype))
                assert tensor['input_positions'].tolist()==m['input_positions']
                assert tensor['kept_input_positions'].tolist()==m['kept_input_positions']
        results.append(r)
    assert len({r['row_index'] for r in results})==len(results)
    complete=len(results)==len(manifest['indices'])
    if args.require_complete:
        assert complete,'Incomplete sample coverage'
    confirmed=[r for r in results if r['localization_status']=='confirmed']
    def aggregate(records,condition):
        values=[]
        for r in records:
            i=r['row_index'];v=next(v for v in r['predictions'] if v['condition']==condition)
            full=next(v for v in r['predictions'] if v['condition']=='full')
            values.append((bool(v['score']['correct']),bool(full['score']['correct']),bool(baseline[i]['score']['correct'])))
        n=len(values);correct=sum(v[0] for v in values)
        return dict(count=n,correct=correct,accuracy=correct/n if n else None,
            historical_difference_pp=100*sum(int(v[0])-int(v[2]) for v in values)/n if n else None,
            rerun_difference_pp=100*sum(int(v[0])-int(v[1]) for v in values)/n if n else None,
            gains_vs_historical=sum(v[0] and not v[2] for v in values),
            losses_vs_historical=sum(not v[0] and v[2] for v in values),
            gains_vs_rerun=sum(v[0] and not v[1] for v in values),
            losses_vs_rerun=sum(not v[0] and v[1] for v in values))
    groups={}
    for r in results:
        task=rows[r['row_index']]['metadata']['task_type'];groups.setdefault(task,[]).append(r)
    summary=dict(complete=complete,expected=len(manifest['indices']),completed=len(results),
        confirmed=len(confirmed),fallbacks=len(results)-len(confirmed),
        not_visible=sum(r['localization_status']=='not_visible' for r in results),
        technical_failures=sum(r['localization_status']=='technical_failure' for r in results),
        coverage=len(confirmed)/len(results) if results else None,
        overall={c:aggregate(results,c) for c in CONDITIONS},
        confirmed_only={c:aggregate(confirmed,c) for c in CONDITIONS},
        historical_baseline_correct=sum(baseline[r['row_index']]['score']['correct'] for r in results),
        historical_full_count=len(baseline),historical_full_correct=sum(r['score']['correct'] for r in baseline.values()),
        actual_retention=sum(r['retained_tokens'] for r in results)/sum(r['visual_tokens'] for r in results) if results else None,
        baseline_prediction_mismatches=[r['row_index'] for r in results if
            next(v for v in r['predictions'] if v['condition']=='full')['prediction']!=baseline[r['row_index']]['prediction']],
        by_task={task:{c:aggregate(rs,c) for c in CONDITIONS} for task,rs in groups.items()},
        feature_vectors_verified=args.verify_features,
        failure_reasons=dict(Counter(json.loads((root/'rows'/f'{r["row_index"]:05d}'/'selection.json').read_text()).get('error','visually_confirmed_absence')
            for r in results if r['localization_status']!='confirmed')))
    historical=[]
    paths=list((ROOT/'results/visual-mean-spinbench-20261101').glob('percent_*/predictions.jsonl'))
    paths+=list((ROOT/'results/visual-ig-spinbench-50steps-20261102/experiments').glob('*/predictions.jsonl'))
    paths+=list((ROOT/'results/visual-ig-spinbench-keep90-20261102/experiments').glob('*/predictions.jsonl'))
    ids={r['row_index'] for r in results}
    for path in sorted(paths):
        data=[json.loads(s) for s in path.read_text().splitlines()];subset=[r for r in data if r['row_index'] in ids]
        assert len(subset)==len(ids)
        historical.append(dict(experiment=path.parent.name,count=len(subset),
            correct=sum(r['score']['correct'] for r in subset),source=str(path)))
    summary['historical_fixed_ratio_on_same_rows']=historical
    write_json(root/'summary.json',summary)
    def percent(v):
        return '—' if v is None else f'{100*v:.2f}%'
    lines=['# SpinBench：关键物体区域 token 保留','',
        f'完成 {len(results)}/{len(manifest["indices"])} 题；定位确认 {len(confirmed)} 题，回退 {len(results)-len(confirmed)} 题。',
        f'实际总体保留比例：{percent(summary["actual_retention"])}。',
        '所有方法使用相同原始提示词和完整原图编码。物体选区冻结后，按每图实际保留数量构建随机和 IG 对照。Gold-IG 是使用标准答案归因的 oracle 对照。',
        '','| 方法 | 正确 / 已完成题数 | 准确率 | 相对本次完整视觉 / 百分点 | 相对历史基线 / 百分点 | 原错变对（历史） | 原对变错（历史） |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for c,v in summary['overall'].items():
        d='—' if v['rerun_difference_pp'] is None else f'{v["rerun_difference_pp"]:+.2f}'
        h='—' if v['historical_difference_pp'] is None else f'{v["historical_difference_pp"]:+.2f}'
        lines.append(f'| {c} | {v["correct"]}/{v["count"]} | {percent(v["accuracy"])} | {d} | {h} | {v["gains_vs_historical"]} | {v["losses_vs_historical"]} |')
    lines+=['','## 定位成功样本','', '| 方法 | 正确 / 定位成功题数 | 准确率 |','|---|---:|---:|']
    for c,v in summary['confirmed_only'].items():
        lines.append(f'| {c} | {v["correct"]}/{v["count"]} | {percent(v["accuracy"])} |')
    lines+=['','## 原实验在相同已完成题目上的结果','',
        '原实验使用固定比例，与本次逐题可变保留预算不同，不能视为精确预算匹配。percent 表示随机替换比例；keep 表示 IG 保留比例。',
        '','| 实验 | 正确 / 相同题数 | 准确率 |','|---|---:|---:|']
    for h in historical:
        lines.append(f'| {h["experiment"]} | {h["correct"]}/{h["count"]} | {percent(h["correct"]/h["count"] if h["count"] else None)} |')
    lines+=['','## 审计与限制','',
        f'- 全部唯一题号覆盖：{complete}；特征向量额外复核：{args.verify_features}。',
        f'- 本次完整视觉与历史基线原始输出不一致的题号：{summary["baseline_prediction_mismatches"]}。',
        '- 定位使用同一 Qwen 模型自检；确认并不等于独立人工标注正确。',
        '- 物体框与 token 网格只要有面积交集就保留；边界 token 可能包含背景。',
        '- 最终视觉 token 已经过完整视觉上下文编码，网格对应关系不证明其仅含局部信息。',
        '- 定位失败按整题回退到完整视觉，并纳入总体分母；成功子集另报。']
    (root/'comparison.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:summary[k] for k in ['complete','completed','confirmed','fallbacks','overall']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()

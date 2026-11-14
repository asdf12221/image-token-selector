"""Validate percentage-based frequent-token ablations and paired accuracy."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_task_hotspot_mean_percent_ablation import BASELINE, CONDITIONS, PERCENTS, sha
from scripts.run_visual_ig_ablation import write_json


def summarize(output, require_complete=False):
    from evaluation.protocols import load_rows,score
    manifest=json.loads((output/'manifest.json').read_text())
    for source,digest in manifest['source_sha256'].items():
        assert sha(ROOT/source)==digest,source
    assert sha(output/'selection_plan.jsonl')==manifest['selection_plan_sha256']
    assert sha(output/'training_rankings.json')==manifest['training_rankings_sha256']
    assert sha(BASELINE)==manifest['input_sha256'][str(BASELINE.relative_to(ROOT))]
    rows=load_rows('spinbench')
    plans={r['row_index']:r for r in map(json.loads,(output/'selection_plan.jsonl').read_text().splitlines())}
    records=[]
    for path in sorted((output/'rows').glob('*/result.json')):
        r=json.loads(path.read_text());i=r['row_index'];plan=plans[i]
        assert r['features_sha256']==plan['features_sha256']
        assert r['task']==plan['task'] and r['all_images_heldout']==plan['all_images_heldout']
        assert len(r['conditions'])==len(CONDITIONS) and {c['condition'] for c in r['conditions']}==set(CONDITIONS)
        for c in r['conditions']:
            assert c['score']==score('spinbench',rows[i],c['prediction'])
            assert len(c['checks'])==len(plan['images'])
            for check,image in zip(c['checks'],plan['images']):
                assert check['tokens']==image['tokens']
                assert check['replaced_indices']==image['masks'][c['condition']]
                assert check['replaced']==len(image['masks'][c['condition']])
                assert check['selected_equal_original_mean'] and check['unselected_unchanged']
                assert check['mean_compute_device'].startswith('cuda')
        r['by_condition']={c['condition']:c for c in r['conditions']}
        records.append(r)
    assert len(records)==len({r['row_index'] for r in records})
    if require_complete:
        assert len(records)==manifest['expected'],'Incomplete experiment'

    def aggregate(rs,condition):
        n=len(rs)
        base=[r['by_condition']['full']['score']['correct'] for r in rs]
        values=[r['by_condition'][condition]['score']['correct'] for r in rs]
        correct=sum(values)
        match='random_'+condition.rsplit('_',1)[1] if condition.startswith('task_freq_') else None
        result=dict(condition=condition,count=n,correct=correct,accuracy=correct/n if n else None,
                    baseline_correct=sum(base),delta_accuracy=(correct-sum(base))/n if n else None,
                    gained=sum(v and not b for v,b in zip(values,base)),lost=sum(b and not v for v,b in zip(values,base)),
                    replaced_tokens=sum(c['replaced'] for r in rs for c in r['by_condition'][condition]['checks']),
                    visual_tokens=sum(c['tokens'] for r in rs for c in r['by_condition'][condition]['checks']))
        result['token_weighted_replacement_fraction']=result['replaced_tokens']/result['visual_tokens'] if result['visual_tokens'] else None
        result['matched_random_accuracy']=sum(r['by_condition'][match]['score']['correct'] for r in rs)/n if n and match else None
        result['delta_vs_matched_random']=result['accuracy']-result['matched_random_accuracy'] if n and match else None
        return result

    supported=[r for r in records if r['all_images_have_training_support']]
    heldout=[r for r in supported if r['all_images_heldout']]
    task_groups={t:[r for r in records if r['task']==t] for t in sorted({r['task'] for r in records})}
    summary=dict(updated_at=time.strftime('%F %T'),completed=len(records),expected=manifest['expected'],
                 complete=len(records)==manifest['expected'],overall=[aggregate(records,c) for c in CONDITIONS],
                 supported_only=[aggregate(supported,c) for c in CONDITIONS],
                 all_images_heldout_supported=[aggregate(heldout,c) for c in CONDITIONS],
                 by_task={t:[aggregate(rs,c) for c in CONDITIONS] for t,rs in task_groups.items()},
                 historical_prediction_mismatches=[r['row_index'] for r in records if not r['historical_prediction_match']],
                 historical_score_mismatches=[r['row_index'] for r in records if not r['historical_score_match']],
                 missing_training_image_instances=manifest['no_training_support_image_instances'],
                 expected_heldout_supported_questions=manifest['heldout_supported_questions'],
                 source_and_plan_sha256_verified=True)
    write_json(output/'summary.json',summary)
    pct=lambda x:'—' if x is None else f'{100*x:.2f}%'
    pp=lambda x:'—' if x is None else f'{100*x:+.2f}'
    labels={'full':'完整视觉基线'}
    for p in PERCENTS:
        labels[f'task_freq_{p:03d}']=f'高频前{p}%换均值'
        labels[f'random_{p:03d}']=f'随机{p}%换均值'
    lines=['# 高频视觉 token 按百分比替换为同图均值', '',
           f'完成 {len(records)}/{manifest["expected"]} 题。'+('全量完成，GPU worker 均为有限任务，结束后退出。' if summary['complete'] else '当前为部分结果，不视为全量准确率。'),
           '', '按任务×网格统计进入 Model-IG 前 10% 的频率：先对同一发现图片的多次出现平均，再对发现图片等权，按频率降序排列全部位置；并列按 token 索引。由此分别替换频率排名前 10%、25%、50%、75% 的位置，每图取 floor(N×p/100)。四档都配同数量随机位置对照。',
           '', '这里 10% 的 IG 入选阈值用于计算频率，10/25/50/75% 是按频率排序后的替换比例；未按每道测试题重新选其 IG 最高位置。完整频率排名已核对与上次发现集热点前缀一致。',
           '', '替换值为该图全部原始视觉 token 的 CUDA FP32 均值转 BF16，其余位置和原始特征精确保持。',
           '', '每题重跑完整视觉基线；保持原提示、128-token greedy generation、历史解析器。整体准确率包含发现集图片；所有题内图片均留出且有训练支持的子集另外汇报。此留出不保证场景或人物独立。',
           '', '|条件|题数|正确数|准确率|相对重跑基线/百分点|原错变对|原对变错|相对同数随机/百分点|实际替换比例|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in summary['overall']:
        lines.append(f'|{labels[g["condition"]]}|{g["count"]}|{g["correct"]}|{pct(g["accuracy"])}|{pp(g["delta_accuracy"])}|{g["gained"]}|{g["lost"]}|{pp(g["delta_vs_matched_random"])}|{pct(g["token_weighted_replacement_fraction"])}|')
    lines+=['','## 所有题内图片均留出的子集','','|条件|题数|正确数|准确率|相对配对基线/百分点|','|---|---:|---:|---:|---:|']
    for g in summary['all_images_heldout_supported']:
        lines.append(f'|{labels[g["condition"]]}|{g["count"]}|{g["correct"]}|{pct(g["accuracy"])}|{pp(g["delta_accuracy"])}|')
    lines+=['',f'没有发现集样本的稀有任务×网格共 {manifest["no_training_support_image_instances"]} 个图像实例：这些图保持原始特征，且不纳入“全部图片有训练支持”的严格子集。',
            '',f'重跑与历史基线文本不一致题号：{summary["historical_prediction_mismatches"]}；正确性不一致题号：{summary["historical_score_mismatches"]}。',
            '', '## 按任务','','|任务|题数|'+'|'.join(labels[c] for c in CONDITIONS)+'|',
            '|---|---:|'+'|'.join('---:' for c in CONDITIONS)+'|']
    flat=[]
    for task,groups in summary['by_task'].items():
        by={g['condition']:g for g in groups}
        lines.append('|'+task+'|'+str(groups[0]['count'])+'|'+'|'.join(pct(by[c]['accuracy']) for c in CONDITIONS)+'|')
        flat.extend(dict(task=task,**g) for g in groups)
    (output/'comparison.md').write_text('\n'.join(lines)+'\n')
    if flat:
        with (output/'by_task.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    doc=ROOT/'docs/task-hotspot-mean-percent-ablation-20261103.md'
    doc.write_text('# 高频 token 按百分比均值消融（2026-11-03）\n\n'
                   f'进度：{len(records)}/{manifest["expected"]}。\n\n'
                   '固定上次 Model-IG 前 10% 在发现图片中的入选频率排序，分别将频率排名前 10%、25%、50%、75% 的位置替换成同图原始 token 均值，每图取 floor(N×p/100)，四档各配同数随机替换，其余位置精确保持。\n\n'
                   '[实时结果与任务分组](../results/task-hotspot-mean-percent-spinbench-20261103/comparison.md)；'
                   '[实验协议](../results/task-hotspot-mean-percent-spinbench-20261103/manifest.json)。\n\n'
                   '每题重跑完整视觉基线；保持历史生成与评分协议。全体和所有题内图片均留出的子集分别汇报。无训练支持的网格保持原始图像。\n\n'
                   '四个有限 GPU worker 完成后自动退出，释放显存；排队期间不加载模型。\n')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--require-complete',action='store_true')
    a=p.parse_args()
    result=summarize(a.output,a.require_complete)
    print(json.dumps({k:result[k] for k in ('completed','expected','complete','overall')},ensure_ascii=False))

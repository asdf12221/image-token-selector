"""Validate full paired coverage and compare post-vision shuffle ablations."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def exact_p(gains, losses):
    n = gains + losses
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(gains, losses) + 1)) / 2**n) if n else 1.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    args = parser.parse_args()
    from evaluation.protocols import load_rows, score, aggregate
    report = {}
    lines = ['# 编码后图像特征 token 打乱：跨 benchmark 对照', '',
             'Qwen3.5-9B；BF16；SDPA；非思考；贪心解码；每题最多 128 token。',
             '保留各 benchmark 的本地参考提示词与评分；128 token 为实验设置，覆盖项目原默认预算。',
             '干预复用 evaluation/models.py：视觉编码及合并后，分别打乱每张图的 pooler_output。固定种子 20261101；CV-Bench 分段通过重放前序 RNG 抽样保持顺序运行的置换，并核对连续运行的重叠题目。', '',
             '| Benchmark / 指标 | 基线 | 打乱后 | 差值（百分点） |',
             '|---|---:|---:|---:|']
    for task, key in [('mmvp', 'mmvp_accuracy'), ('cv_bench', 'cv_bench_acc')]:
        rows = load_rows(task)
        variants = {}
        for variant in ['baseline', 'shuffle']:
            folder = args.campaign / task / variant
            path = folder / 'predictions.jsonl'
            records = [json.loads(s) for s in path.read_text().splitlines()]
            assert len(records) == len(rows)
            assert sorted(r['row_index'] for r in records) == list(range(len(rows)))
            records.sort(key=lambda r: r['row_index'])
            assert all(score(task, rows[i], r['prediction']) == r['score'] for i, r in enumerate(records))
            metrics = aggregate(task, records)
            summary = json.loads((folder / 'summary.json').read_text())
            assert summary['complete'] and summary['metrics'] == metrics
            check = json.loads((folder / 'intervention_check.json').read_text())
            assert check['images'] == len(rows) and check['verified_feature_multisets'] == 3
            assert check['changed_images'] == (len(rows) if variant == 'shuffle' else 0)
            variants[variant] = {'records': records, 'metrics': metrics,
                'correct': sum(r['score'][key]['is_correct'] for r in records),
                'empty_outputs': sum(not r['prediction'].strip() for r in records),
                'unparsed_outputs': sum(not r['score'][key].get('pred_letter' if task == 'mmvp' else 'pred_parsed') for r in records),
                'budget_exhausted': sum(r['generation']['budget_exhausted'] for r in records),
                'predictions_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'intervention_check': check}
        base, shuffled = [variants[v]['records'] for v in ['baseline', 'shuffle']]
        gains = sum(not b['score'][key]['is_correct'] and s['score'][key]['is_correct'] for b, s in zip(base, shuffled))
        losses = sum(b['score'][key]['is_correct'] and not s['score'][key]['is_correct'] for b, s in zip(base, shuffled))
        paired = {'gains': gains, 'losses': losses, 'exact_mcnemar_p': exact_p(gains, losses),
                  'changed_predictions': sum(b['prediction'] != s['prediction'] for b, s in zip(base, shuffled))}
        if task == 'mmvp':
            base_pairs = [all(base[i+j]['score'][key]['is_correct'] for j in [0, 1]) for i in range(0, len(rows), 2)]
            shuffle_pairs = [all(shuffled[i+j]['score'][key]['is_correct'] for j in [0, 1]) for i in range(0, len(rows), 2)]
            pg = sum(not b and s for b, s in zip(base_pairs, shuffle_pairs))
            pl = sum(b and not s for b, s in zip(base_pairs, shuffle_pairs))
            paired['pairs'] = {'count': len(base_pairs), 'gains': pg, 'losses': pl, 'exact_mcnemar_p': exact_p(pg, pl)}
        else:
            groups = defaultdict(lambda: {'count': 0, 'baseline_correct': 0, 'shuffle_correct': 0})
            for row, b, s in zip(rows, base, shuffled):
                group = groups[str(row['task'])]
                group['count'] += 1
                group['baseline_correct'] += b['score'][key]['is_correct']
                group['shuffle_correct'] += s['score'][key]['is_correct']
            paired['by_task'] = dict(groups)
        for metric, value in variants['baseline']['metrics'].items():
            other = variants['shuffle']['metrics'][metric]
            lines.append(f'| {task} / {metric} | {value:.2%} | {other:.2%} | {(other-value)*100:+.2f} |')
        report[task] = {'count': len(rows), 'variants': {v: {k: x for k, x in data.items() if k != 'records'} for v, data in variants.items()}, 'paired': paired}
    lines.extend(['', '逐题重算评分、全量唯一覆盖、最终汇总和干预执行检查全部通过。',
                  '单次随机种子结果；小幅变化不等同于统计等价。MMVP 同时报告成对正确率与单题正确率。', '',
                  '配对变化、生成异常统计及 CV-Bench 任务分项见 comparison.json。'])
    (args.campaign / 'comparison.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    (args.campaign / 'comparison.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()

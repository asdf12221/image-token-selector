"""Merge complete visual mean ablation shards and independently rescore."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PERCENTS = [0, 10, 25, 50, 75, 100]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    args = parser.parse_args()
    from evaluation.protocols import load_rows, score
    rows = load_rows('spinbench')
    experiments = args.campaign/'experiments'
    independent = experiments.is_dir()
    shards = sorted((experiments if independent else args.campaign/'shards').iterdir())
    configs = [json.loads((shard/'config.json').read_text()) for shard in shards]
    assert all(c['source_sha256'] == configs[0]['source_sha256'] for c in configs)
    assert all(c['seed'] == configs[0]['seed'] for c in configs)
    checks = []
    reference_signatures = None
    for shard, config in zip(shards, configs):
        configs_by_p = [json.loads((shard/f'check_{p:03d}.json').read_text()) for p in config['percentages']]
        signatures = [[(img['tokens'], img['permutation_sha256']) for img in c['images']] for c in configs_by_p]
        assert all(s == signatures[0] for s in signatures), 'Masks are not nested'
        if independent:
            assert config['start'] == 0 and config['end'] == len(rows)
            assert len(config['percentages']) == 1
            if reference_signatures is None:
                reference_signatures = signatures[0]
            assert signatures[0] == reference_signatures, 'Independent experiment masks differ'
        assert all(img['selected'] == img['tokens']*c['percent']//100 and img['unselected_unchanged'] and img['selected_equal_original_mean'] for c in configs_by_p for img in c['images'])
        checks.append({'experiment': shard.name, 'nested_masks_verified': True})
    merged = {}
    for percent in PERCENTS:
        records = []
        for shard, config in zip(shards, configs):
            if percent not in config['percentages']:
                continue
            records.extend(json.loads(s) for s in (shard/f'percent_{percent:03d}.jsonl').read_text().splitlines())
        records.sort(key=lambda r: r['row_index'])
        assert [r['row_index'] for r in records] == list(range(len(rows)))
        assert all(r['percent'] == percent for r in records)
        assert all(score('spinbench', rows[i], r['prediction']) == r['score'] for i, r in enumerate(records))
        path = args.campaign/f'percent_{percent:03d}'
        path.mkdir(exist_ok=True)
        text = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records)
        (path/'predictions.jsonl').write_text(text)
        correct = sum(r['score']['correct'] for r in records)
        summary = {'percent': percent, 'count': len(rows), 'complete': True,
                   'correct': correct, 'accuracy': correct/len(rows),
                   'visual_tokens': sum(r['visual_tokens'] for r in records),
                   'replaced_tokens': sum(r['replaced_tokens'] for r in records),
                   'empty_outputs': sum(not r['prediction'].strip() for r in records),
                   'unparsed_outputs': sum(r['score']['parsed'] is None for r in records),
                   'budget_exhausted': sum(r['generation']['budget_exhausted'] for r in records),
                   'predictions_sha256': hashlib.sha256(text.encode()).hexdigest()}
        summary['actual_replacement_fraction'] = summary['replaced_tokens']/summary['visual_tokens']
        base = records if percent == 0 else merged[0]['records']
        assert all(r['visual_tokens'] == b['visual_tokens'] for r, b in zip(records, base))
        gains = sum(not b['score']['correct'] and r['score']['correct'] for b, r in zip(base, records))
        losses = sum(b['score']['correct'] and not r['score']['correct'] for b, r in zip(base, records))
        n = gains+losses
        summary.update(gains=gains, losses=losses,
                       difference_pp=(correct-sum(r['score']['correct'] for r in base))/len(rows)*100,
                       exact_mcnemar_p=min(1., 2*sum(math.comb(n,k) for k in range(min(gains,losses)+1))/2**n) if n else 1.)
        groups = defaultdict(lambda: {'count': 0, 'correct': 0})
        for row, record in zip(rows, records):
            group = groups[row.get('metadata', {}).get('task_type', 'unknown')]
            group['count'] += 1
            group['correct'] += record['score']['correct']
        for group in groups.values():
            group['accuracy'] = group['correct']/group['count']
        summary['by_task'] = dict(groups)
        (path/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n')
        merged[percent] = {'summary': summary, 'records': records}
    report = {'task': 'spinbench', 'model': 'Qwen3.5-9B', 'complete': True,
              'count_per_percentage': len(rows), 'seed': configs[0]['seed'],
              'mean': configs[0]['mean'], 'selection': configs[0]['selection'],
              'mask_checks': checks, 'results': [merged[p]['summary'] for p in PERCENTS]}
    (args.campaign/'curve.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    lines = ['# SpinBench：视觉 token 平均向量替换', '',
             'Qwen3.5-9B；BF16 / SDPA；非思考、贪心解码；每题最多生成 128 token；每个比例均覆盖完整 2,739 题。',
             '在视觉编码与 patch 合并之后，分别计算每张图原始 pooler_output 的 token 均值向量。随机选定位置，以该图均值替换；未选位置、文字和位置编号保持原值。',
             '选择数量为每张图 floor(N × 比例)。每题固定随机排序，各比例使用嵌套子集。均值始终来自替换前全部 token，以 FP32 求均值后转回 BF16。', '',
             '| 名义替换比例 | 实际 token 替换比例 | 正确数 | 准确率 | 相对 0%（百分点） |',
             '|---|---:|---:|---:|---:|']
    for p in PERCENTS:
        s = merged[p]['summary']
        lines.append(f'| {p}% | {s["actual_replacement_fraction"]:.2%} | {s["correct"]}/{len(rows)} | {s["accuracy"]:.2%} | {s["difference_pp"]:+.2f} |')
    lines.extend(['', '全部比例的唯一题号覆盖、逐题评分复算、特征长度一致性与各实验首题的嵌套掩码检查均通过。',
                  '这是一次固定随机种子的替换曲线。未选中的特征此前仍经过完整视觉编码；替换为均值也保留了每张图的全局特征，不能视作移除全部视觉信息。',
                  '配对变化、未解析答案、空输出、生成上限和任务分项见 curve.json。各比例的 p 值为未经多重比较校正的探索性配对检验。'])
    (args.campaign/'curve.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()

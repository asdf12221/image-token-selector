"""Independently rescore IG retention experiments and audit saved attribution masks."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign', type=Path)
    args = p.parse_args()
    from evaluation.protocols import load_rows, score
    from scripts.run_visual_ig_ablation import write_json
    rows = load_rows('spinbench')
    manifest = json.loads((args.campaign/'manifest.json').read_text())
    keeps = manifest['keep_percentages']
    cache_root = Path(manifest.get('attribution_cache', str(args.campaign/'attributions')))
    replacement = manifest.get('replacement', 'mean')
    mean_references = {}
    if replacement == 'random-top10':
        for previous in ['visual-ig-spinbench-50steps-20261102', 'visual-ig-spinbench-keep90-20261102']:
            comparison = json.loads((ROOT/'results'/previous/'comparison.json').read_text())
            for result in comparison['results']:
                mean_references[(result['target'], result['keep_percent'])] = result['accuracy']
    base_path = ROOT/'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl'
    base = [json.loads(s) for s in base_path.read_text().splitlines()]
    assert [r['row_index'] for r in base] == list(range(len(rows)))
    assert all(score('spinbench', row, rec['prediction']) == rec['score'] for row, rec in zip(rows, base))
    baseline_accuracy = sum(r['score']['correct'] for r in base)/len(base)
    all_results = []
    for target in ['model', 'gold']:
        for keep in keeps:
            path = args.campaign/'experiments'/f'{target}_keep_{keep:03d}'
            config = json.loads((path/'config.json').read_text())
            assert config['steps'] == 50 and config['target'] == target and config['keep_percent'] == keep
            assert config.get('replacement', 'mean') == replacement
            if replacement == 'random-top10':
                assert config['replacement_seed'] == manifest['replacement_seed']
                assert config['cache_only']
            assert config['source_sha256']['datasets/SpinBench/test.jsonl'] == hashlib.sha256(
                (ROOT/'datasets/SpinBench/test.jsonl').read_bytes()).hexdigest()
            records = [json.loads(s) for s in (path/'predictions.jsonl').read_text().splitlines()]
            records.sort(key=lambda record: record['row_index'])
            assert [r['row_index'] for r in records] == list(range(len(rows)))
            groups = defaultdict(lambda: {'count': 0, 'correct': 0})
            for i, (row, rec) in enumerate(zip(rows, records)):
                assert rec['target'] == target and rec['keep_percent'] == keep and rec['steps'] == 50
                if replacement == 'random-top10':
                    assert rec['replacement'] == replacement and rec['replacement_seed'] == manifest['replacement_seed']
                assert score('spinbench', row, rec['prediction']) == rec['score']
                cached = cache_root/target/f'{i:05d}.json'
                assert hashlib.sha256(cached.read_bytes()).hexdigest() == rec['attribution_sha256']
                attribution = json.loads(cached.read_text())
                assert attribution['steps'] == 50 and attribution['row_index'] == i
                assert attribution['target_option'] == rec['target_option']
                if target == 'gold':
                    assert attribution['target_option'] == row['answer'].strip()
                else:
                    j = max(range(len(attribution['option_letters'])),
                            key=lambda j: attribution['original_option_logits'][j])
                    assert attribution['target_option'] == attribution['option_letters'][j]
                assert len(rec['checks']) == len(attribution['scores']) == len(attribution['tokens_per_image'])
                for image_index, (check, importance) in enumerate(zip(rec['checks'], attribution['scores'])):
                    assert check['tokens'] == len(importance)
                    n = len(importance)*keep//100
                    expected = sorted(range(len(importance)), key=lambda j: (-importance[j], j))[:n]
                    assert check['kept_indices'] == expected and check['retained'] == n
                    assert check['retained_unchanged']
                    if replacement == 'random-top10':
                        assert check['replacement'] == replacement and check['donor_percent'] == 10
                        pool = sorted(range(len(importance)), key=lambda j: (-importance[j], j))[:len(importance)*10//100]
                        assert pool and check['donor_pool_indices'] == pool
                        local_seed = int.from_bytes(hashlib.sha256(
                            f'{manifest["replacement_seed"]}:{i}:{image_index}'.encode()).digest()[:8], 'big')
                        generator = random.Random(local_seed)
                        sources = [pool[generator.randrange(len(pool))] for _ in importance]
                        for j in expected:
                            sources[j] = j
                        assert check['rng_seed'] == local_seed and check['source_indices'] == sources
                        assert check['others_equal_sampled_original_token']
                    else:
                        assert check['others_equal_original_mean']
                assert sum(c['tokens'] for c in rec['checks']) == rec['visual_tokens']
                assert sum(c['retained'] for c in rec['checks']) == rec['retained_tokens']
                g = groups[row.get('metadata', {}).get('task_type', 'unknown')]
                g['count'] += 1
                g['correct'] += rec['score']['correct']
            for g in groups.values():
                g['accuracy'] = g['correct']/g['count']
            correct = sum(r['score']['correct'] for r in records)
            residuals = [r['ig_diagnostics']['completeness_residual'] for r in records]
            result = {'target': target, 'label_informed': target == 'gold', 'keep_percent': keep,
                'steps': 50, 'count': len(records), 'correct': correct,
                'accuracy': correct/len(records),
                'difference_from_baseline_pp': (correct/len(records)-baseline_accuracy)*100,
                'actual_retained_fraction': sum(r['retained_tokens'] for r in records)/sum(r['visual_tokens'] for r in records),
                'unparsed': sum(r['score']['parsed'] is None for r in records),
                'budget_exhausted': sum(r['generation']['budget_exhausted'] for r in records),
                'completeness_residual_mean_absolute': statistics.mean(abs(r) for r in residuals),
                'completeness_residual_max_absolute': max(abs(r) for r in residuals),
                'by_task': dict(groups), 'complete': True, 'masks_verified': True}
            if replacement == 'random-top10':
                reference = mean_references[(target, keep)]
                result.update(replacement=replacement, replacement_seed=manifest['replacement_seed'],
                    donor_percent=10, donors_verified=True, mean_replacement_accuracy=reference,
                    difference_from_mean_pp=(correct/len(records)-reference)*100)
            write_json(path/'summary.json', result)
            all_results.append(result)
    write_json(args.campaign/'comparison.json', {'model': 'Qwen3.5-9B', 'task': 'spinbench',
        'baseline_accuracy': baseline_accuracy, 'baseline_predictions': str(base_path),
        'baseline_predictions_sha256': hashlib.sha256(base_path.read_bytes()).hexdigest(),
        'results': all_results, 'replacement': replacement, 'complete': True})
    title = '# SpinBench：50 步 IG 排名后保留视觉 token'
    replacement_description = '逐图保留 floor(N × 保留比例) 个原始 token，其余替换成该图原始均值；位置与文字不变。'
    if replacement == 'random-top10':
        title += '，随机复制前 10% Token 替代均值填充'
        replacement_description = ('逐图保留 floor(N × 保留比例) 个原始 token；其余位置从该图 IG 排名前 floor(N × 10%) 的原始特征中均匀、有放回抽样复制。'
            f'随机种子 {manifest["replacement_seed"]}；按题号和图号独立派生，各保留比例与目标使用相同随机抽样位置。图片间不混用，位置与文字不变。')
    lines = [title, '',
        '每组独立完整评测 2739 题。原始提示词、128 token 生成预算、BF16 / SDPA、贪心解码保持一致。',
        'IG 目标：原图下最倾向选项的 next-token logit，或标准答案选项的 next-token logit；在积分路径上固定目标。',
        '逐图以原始视觉特征均值为起点，按 k/50（k=1..50）计算右端点积分，按有符号 IG 降序排名。',
        replacement_description, '',
        f'完整视觉 baseline：{baseline_accuracy:.2%}（复用此前已验证结果）。', '',
        '| 目标 | 保留比例 | 准确率 | 相对 baseline（百分点） |', '|---|---:|---:|---:|']
    for r in all_results:
        lines.append(f'| {"模型最倾向选项" if r["target"] == "model" else "标准答案（oracle）"} | {r["keep_percent"]}% | {r["accuracy"]:.2%} | {r["difference_from_baseline_pp"]:+.2f} |')
    if replacement == 'random-top10':
        lines += ['', '| 目标 | 保留比例 | 均值填充准确率 | 随机复制准确率 | 差值（百分点） |', '|---|---:|---:|---:|---:|']
        for r in all_results:
            lines.append(f'| {r["target"]} | {r["keep_percent"]}% | {r["mean_replacement_accuracy"]:.2%} | {r["accuracy"]:.2%} | {r["difference_from_mean_pp"]:+.2f} |')
    approximation_note = '均值仍含全局图像信息；50 步是数值近似，IG 完备性残差及生成上限统计见 comparison.json。'
    if replacement == 'random-top10':
        approximation_note = '已复核每个替换位置的同图前 10% 来源及随机抽样；IG 仍复用逐图均值路径的 50 步排名，本轮仅改变评测时的填充值。'
    lines += ['', '已验证全量唯一覆盖、逐题评分、每题排名缓存与保留掩码。',
        '标准答案组使用标签选目标，是归因分析实验，不代表无标签推理性能。',
        approximation_note,
        '论文使用 50 步 IG 定位高归因 token，但原论文的均值消融采用 ImageNet 跨图均值。本实验遵循用户指定的逐图均值路径，属于适配实验。']
    (args.campaign/'comparison.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()

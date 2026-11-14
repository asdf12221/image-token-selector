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
    top10_comparison=json.loads((ROOT/'results/visual-ig-spinbench-random-top10-20261102/comparison.json').read_text())
    top10_references={(r['target'],r['keep_percent']):r['accuracy'] for r in top10_comparison['results']}
    if replacement == 'mean-gaussian':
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
    gaussian_hashes = {}
    for target in ['model', 'gold']:
        for keep in keeps:
            path = args.campaign/'experiments'/f'{target}_keep_{keep:03d}'
            config = json.loads((path/'config.json').read_text())
            assert config['steps'] == 50 and config['target'] == target and config['keep_percent'] == keep
            assert config.get('replacement', 'mean') == replacement
            if replacement == 'mean-gaussian':
                assert config['replacement_seed'] == manifest['replacement_seed']
                assert config['noise_scale'] == manifest['noise_scale'] == 0.1
                assert config['cache_only']
            assert config['source_sha256']['datasets/SpinBench/test.jsonl'] == hashlib.sha256(
                (ROOT/'datasets/SpinBench/test.jsonl').read_bytes()).hexdigest()
            records = [json.loads(s) for s in (path/'predictions.jsonl').read_text().splitlines()]
            records.sort(key=lambda record: record['row_index'])
            assert [r['row_index'] for r in records] == list(range(len(rows)))
            groups = defaultdict(lambda: {'count': 0, 'correct': 0})
            for i, (row, rec) in enumerate(zip(rows, records)):
                assert rec['target'] == target and rec['keep_percent'] == keep and rec['steps'] == 50
                if replacement == 'mean-gaussian':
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
                    if replacement == 'mean-gaussian':
                        import torch
                        from evaluation.visual_gaussian_replacement import gaussian_seed
                        assert check['replacement'] == replacement and check['noise_scale'] == 0.1
                        assert check['noise_mode'] == 'independent-per-position'
                        local_seed=gaussian_seed(manifest['replacement_seed'],i,image_index)
                        assert check['rng_seed']==local_seed and check['others_equal_gaussian_mean']
                        key=(local_seed,check['tokens'],check['feature_dim'])
                        if key not in gaussian_hashes:
                            samples=torch.randn((check['tokens'],check['feature_dim']),dtype=torch.float32,
                                generator=torch.Generator(device='cpu').manual_seed(local_seed))
                            gaussian_hashes[key]=hashlib.sha256(samples.numpy().tobytes()).hexdigest()
                        assert check['gaussian_samples_sha256']==gaussian_hashes[key]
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
            if replacement == 'mean-gaussian':
                reference = mean_references[(target, keep)]
                result.update(replacement=replacement, replacement_seed=manifest['replacement_seed'],
                    noise_scale=0.1, gaussian_samples_verified=True, mean_replacement_accuracy=reference,
                    difference_from_mean_pp=(correct/len(records)-reference)*100,
                    top10_reference_accuracy=top10_references[(target,keep)],
                    difference_from_top10_pp=(correct/len(records)-top10_references[(target,keep)])*100)
            write_json(path/'summary.json', result)
            all_results.append(result)
    write_json(args.campaign/'comparison.json', {'model': 'Qwen3.5-9B', 'task': 'spinbench',
        'baseline_accuracy': baseline_accuracy, 'baseline_predictions': str(base_path),
        'baseline_predictions_sha256': hashlib.sha256(base_path.read_bytes()).hexdigest(),
        'results': all_results, 'replacement': replacement, 'complete': True})
    title = '# SpinBench：50 步 IG 排名后保留视觉 token'
    replacement_description = '逐图保留 floor(N × 保留比例) 个原始 token，其余替换成该图原始均值；位置与文字不变。'
    if replacement == 'mean-gaussian':
        title += '，逐位置独立高斯噪声叠加均值填充'
        replacement_description = ('保留原始 token，其余逐位置独立填入 μ + 0.1×σ×Z；'
            'μ、σ 为同图原始 token 逐通道的 FP32 均值和总体标准差，Z 为标准高斯。'
            '固定种子 20261103，按题号图号派生 CPU FP32 RNG；跨保留比例和目标共用抽样。')
    lines = [title, '',
        '每组独立完整评测 2739 题。原始提示词、128 token 生成预算、BF16 / SDPA、贪心解码保持一致。',
        'IG 目标：原图下最倾向选项的 next-token logit，或标准答案选项的 next-token logit；在积分路径上固定目标。',
        '逐图以原始视觉特征均值为起点，按 k/50（k=1..50）计算右端点积分，按有符号 IG 降序排名。',
        replacement_description, '',
        f'完整视觉 baseline：{baseline_accuracy:.2%}（复用此前已验证结果）。', '',
        '| 目标 | 保留比例 | 准确率 | 相对 baseline（百分点） |', '|---|---:|---:|---:|']
    for r in all_results:
        lines.append(f'| {"模型最倾向选项" if r["target"] == "model" else "标准答案（oracle）"} | {r["keep_percent"]}% | {r["accuracy"]:.2%} | {r["difference_from_baseline_pp"]:+.2f} |')
    if replacement == 'mean-gaussian':
        lines += ['', '| 目标 | 保留比例 | 均值填充准确率 | 高斯均值准确率 | 差值（百分点） |', '|---|---:|---:|---:|---:|']
        for r in all_results:
            lines.append(f'| {r["target"]} | {r["keep_percent"]}% | {r["mean_replacement_accuracy"]:.2%} | {r["accuracy"]:.2%} | {r["difference_from_mean_pp"]:+.2f} |')
    lines += ['', '|目标|保留比例|均值填充|前10%复制填充|高斯均值填充|', '|---|---:|---:|---:|---:|']
    for r in all_results:
        lines.append(f"|{r['target']}|{r['keep_percent']}%|{r['mean_replacement_accuracy']:.2%}|{r['top10_reference_accuracy']:.2%}|{r['accuracy']:.2%}|")
    approximation_note = '均值仍含全局图像信息；50 步是数值近似，IG 完备性残差及生成上限统计见 comparison.json。'
    if replacement == 'mean-gaussian':
        approximation_note = '已复核逐位置标准高斯样本摘要、原始保留掩码、种子与 0.1 倍逐通道标准差配置；IG 排名继续沿用均值路径。'
    lines += ['', '已验证全量唯一覆盖、逐题评分、每题排名缓存与保留掩码。',
        '标准答案组使用标签选目标，是归因分析实验，不代表无标签推理性能。',
        approximation_note,
        '论文使用 50 步 IG 定位高归因 token，但原论文的均值消融采用 ImageNet 跨图均值。本实验遵循用户指定的逐图均值路径，属于适配实验。']
    (args.campaign/'comparison.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()

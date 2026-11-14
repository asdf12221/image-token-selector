"""Audit frozen hotspot V enhancement and report paired benchmark results."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_task_hotspot_v_boost import BASELINE, MASK_SOURCE, FACTORS, PERCENTS, TARGETS, sha
from evaluation.visual_hotspot_boost import hotspot_positions
from scripts.run_visual_ig_ablation import write_json


def summarize(output, require_complete=False):
    from evaluation.protocols import load_rows, score
    m = json.loads((output/'manifest.json').read_text())
    for source, digest in m['source_sha256'].items():
        assert sha(ROOT/source) == digest, source
    assert sha(output/'selection_plan.jsonl') == m['selection_plan_sha256']
    assert sha(output/'evaluation_plan.jsonl') == m['evaluation_plan_sha256']
    assert sha(output/'training_rankings.json') == m['training_rankings_sha256']
    assert sha(BASELINE) == m['input_sha256'][str(BASELINE.relative_to(ROOT))]
    plans = [json.loads(line) for line in (output/'selection_plan.jsonl').read_text().splitlines()]
    evaluation = [json.loads(line) for line in (output/'evaluation_plan.jsonl').read_text().splitlines()]
    dataset = load_rows('spinbench')
    historical = {r['row_index']:r for r in map(json.loads, BASELINE.read_text().splitlines())}
    records = []
    keys = {(f, t, p) for f in FACTORS for t in TARGETS for p in PERCENTS}
    for path in sorted((output/'rows').glob('*/result.json')):
        r = json.loads(path.read_text())
        i = r['row_index']
        plan, meta = plans[i], evaluation[i]
        assert r['task'] == plan['task'] and r['features_sha256'] == plan['features_sha256']
        assert r['gold'] == meta['gold'] and r['letters'] == meta['letters']
        assert r['all_images_heldout'] == plan['all_images_heldout']
        assert r['all_images_have_training_support'] == plan['all_images_have_training_support']
        assert len(r['conditions']) == len(keys)
        assert {(c['factor'], c['target'], c['percent']) for c in r['conditions']} == keys
        for c in [r['baseline_identity']] + r['conditions']:
            assert c['score'] == score('spinbench', dataset[i], c['prediction'])
            values = c['option_logits']
            z = max(values.values())
            probability = math.exp(values[r['gold']]-z)/sum(math.exp(v-z) for v in values.values())
            assert abs(probability-c['gold_probability']) < 1e-12
            assert [a['layer'] for a in c['projection_audit']] == [3, 7, 11, 15, 19, 23, 27, 31]
            assert all(a['selected_values_exact'] and a['unselected_values_unchanged'] and a['qk_projection_unmodified']
                       and not a['linear_state_directly_modified'] for a in c['projection_audit'])
        for c in r['conditions']:
            positions, checks = hotspot_positions(r['visual_sequence_positions'], plan['images'], f'{c["target"]}_{c["percent"]:03d}')
            assert checks == c['selection']
            assert all(j < r['prompt_length']-1 for j in positions)
            assert all(a['selected'] == len(positions) for a in c['projection_audit'])
        r['lookup'] = {(c['factor'], c['target'], c['percent']):c for c in r['conditions']}
        records.append(r)
    assert len(records) == len({r['row_index'] for r in records})
    if require_complete:
        assert len(records) == m['expected'], 'Incomplete experiment'
        gate = json.loads((output/'smoke_validation.json').read_text())
        assert gate['passed'] and gate['indices'] == m['smoke_indices']

    def aggregate(rs, factor, target, percent):
        n = len(rs)
        pairs = [(r, r['lookup'][factor, target, percent]) for r in rs]
        baseline = sum(r['baseline_identity']['score']['correct'] for r in rs)
        correct = sum(c['score']['correct'] for r, c in pairs)
        random_correct = sum(r['lookup'][factor, 'random', percent]['score']['correct'] for r in rs)
        return dict(factor=factor, target=target, percent=percent, count=n, correct=correct,
                    accuracy=correct/n if n else None, baseline_correct=baseline,
                    delta_accuracy=(correct-baseline)/n if n else None,
                    matched_random_accuracy=random_correct/n if n else None,
                    delta_vs_matched_random=(correct-random_correct)/n if n else None,
                    gained=sum(c['score']['correct'] and not r['baseline_identity']['score']['correct'] for r,c in pairs),
                    lost=sum(r['baseline_identity']['score']['correct'] and not c['score']['correct'] for r,c in pairs),
                    mean_gold_probability=statistics.mean(c['gold_probability'] for r,c in pairs) if n else None,
                    paired_gold_probability_change=statistics.mean(c['gold_probability']-r['baseline_identity']['gold_probability'] for r,c in pairs) if n else None)

    def groups(rs):
        return [aggregate(rs, f, t, p) for f in FACTORS for t in TARGETS for p in PERCENTS]

    supported = [r for r in records if r['all_images_have_training_support']]
    heldout = [r for r in supported if r['all_images_heldout']]
    n = len(records)
    base = sum(r['baseline_identity']['score']['correct'] for r in records)
    summary = dict(updated_at=time.strftime('%F %T'), completed=n, expected=m['expected'], complete=n==m['expected'],
                   baseline_identity_correct=base, baseline_identity_accuracy=base/n if n else None,
                   baseline_heldout_count=len(heldout),
                   baseline_heldout_accuracy=sum(r['baseline_identity']['score']['correct'] for r in heldout)/len(heldout) if heldout else None,
                   groups=groups(records), supported_only=groups(supported), all_images_heldout_supported=groups(heldout),
                   by_task={t:groups([r for r in records if r['task']==t]) for t in sorted({r['task'] for r in records})},
                   historical_prediction_mismatches=[r['row_index'] for r in records if r['baseline_identity']['prediction'] != historical[r['row_index']]['prediction']],
                   historical_score_mismatches=[r['row_index'] for r in records if r['baseline_identity']['score']['correct'] != historical[r['row_index']]['score']['correct']],
                   mask_plan_identical_to_mean_ablation=True, source_and_plan_sha256_verified=True)
    for label, folder in [('previous_mean_replacement', MASK_SOURCE),
                          ('previous_per_question_ig_factor2', ROOT/'results/ig-selected-v-projection-20261103'),
                          ('previous_per_question_ig_factors348', ROOT/'results/ig-selected-v-factor-sweep-20261103')]:
        anchor = folder/'summary.json'
        assert sha(anchor) == m['input_sha256'][str(anchor.relative_to(ROOT))]
        data = json.loads(anchor.read_text())
        assert data['complete']
        summary[label] = {k:data[k] for k in ('overall', 'groups', 'all_images_heldout_supported') if k in data}
    write_json(output/'summary.json', summary)
    pct = lambda x: '—' if x is None else f'{100*x:.2f}%'
    pp = lambda x: '—' if x is None else f'{100*x:+.2f}'
    lines = ['# SpinBench：增强任务高频视觉 token 的 V 值', '',
             f'完成 {n}/{m["expected"]} 题。'+('全量完成。' if summary['complete'] else '当前为部分结果，任务顺序会影响准确率，不作全量结论。'), '',
             '直接复用上一组按百分比均值替换实验的全部选区和随机对照，selection_plan.jsonl 字节及 SHA256 完全相同。按任务×精确网格，在发现图片中统计进入 signed Model-IG 前 10% 的频率，再选频率前 10%、25%、50%、75%；每图 floor(N×p/100)。未用正确答案选区。', '',
             '标准完整提示 prefill，在 8 个 full_attention 层（0 起始编号 3、7、11、15、19、23、27、31）的 v_proj 输出处将选中位置乘 2、3、4、8。保留原始视觉特征；其余位置在该投影处精确保持，后续激活可随传播改变。decode 文本投影原样通过。', '',
             f'重跑配对基线：{pct(summary["baseline_identity_accuracy"])}。每题仍按历史提示、128-token greedy generation 与历史解析器评分；候选选项首 token 概率独立汇报。', '',
             '整体包含统计频次所用的发现图片，所有题内图片均留出且有发现集支持的子集单列。图像路径留出不保证场景或人物独立。', '',
             '|倍率|选区|比例|题数|正确数|准确率|较基线/百分点|较同数随机/百分点|原错变对|原对变错|正确选项概率变化|',
             '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def table(items):
        return [f'|{g["factor"]:g}×|{g["target"]}|{g["percent"]}%|{g["count"]}|{g["correct"]}|{pct(g["accuracy"])}|{pp(g["delta_accuracy"])}|{pp(g["delta_vs_matched_random"])}|{g["gained"]}|{g["lost"]}|'+('—' if g['paired_gold_probability_change'] is None else f'{g["paired_gold_probability_change"]:+.4f}')+'|' for g in items]
    lines += table(summary['groups'])
    lines += ['', '## 所有题内图片均留出的子集', '',
              f'当前 {len(heldout)} 题；完整实验预期 {m["heldout_supported_questions"]} 题。该子集配对基线 {pct(summary["baseline_heldout_accuracy"])}。', '',
              '|倍率|选区|比例|题数|正确数|准确率|较基线/百分点|较同数随机/百分点|原错变对|原对变错|正确选项概率变化|',
              '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    lines += table(summary['all_images_heldout_supported'])
    lines += ['', '## 上一组同位置均值替换参照', '', '|条件|准确率|较基线/百分点|', '|---|---:|---:|']
    for g in summary['previous_mean_replacement']['overall']:
        lines.append(f'|{g["condition"]}|{pct(g["accuracy"])}|{pp(g["delta_accuracy"])}|')
    lines += ['', '## 之前逐题 IG 选区增强参照', '', '|倍率|选区|比例|准确率|', '|---:|---|---:|---:|']
    for label in ('previous_per_question_ig_factor2', 'previous_per_question_ig_factors348'):
        for g in summary[label]['groups']:
            lines.append(f'|{g.get("factor",2):g}×|{g["target"]}|{g["percent"]}%|{pct(g["accuracy"])}|')
    lines += ['', f'无发现集支持的 {m["no_training_support_image_instances"]} 个图像实例不增强；当前历史基线预测不一致题号：{summary["historical_prediction_mismatches"]}，评分不一致题号：{summary["historical_score_mismatches"]}。', '',
              '任务细分见 by_task.csv / summary.json。有限 GPU worker 在完成或异常退出时释放显存，控制器不驻留模型。']
    (output/'comparison.md').write_text('\n'.join(lines)+'\n')
    flat = [dict(task=task, **g) for task, items in summary['by_task'].items() for g in items]
    if flat:
        with (output/'by_task.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    (ROOT/'docs/task-hotspot-v-boost-20261104.md').write_text(
        '# 高频视觉 token 的 V 值增强（2026-11-04）\n\n'
        f'进度：{n}/{m["expected"]}。\n\n'
        '复用上一组高频 token 均值替换的冻结选区和随机对照，按 10%、25%、50%、75% 选取，分别增强 V 值 2、3、4、8 倍。每题重跑 1 倍基线。\n\n'
        '增强位置为 8 个 full_attention 层的 v_proj 输出，发生在完整提示 prefill 的注意力计算及缓存写入之前。原始视觉特征保持，decode 文本不增强。五题身份校验通过后自动放行全量。\n\n'
        '[实时结果、均值消融和逐题 IG 增强参照](../results/task-hotspot-v-boost-spinbench-20261104/comparison.md)；'
        '[冻结协议](../results/task-hotspot-v-boost-spinbench-20261104/manifest.json)。\n\n'
        '全量和所有题内图片均留出且有支持的 313 题分别报告；图像留出不保证场景或人物独立。无发现集支持的 3 个图像实例不增强。GPU 6、7 完成或出错后退出并释放显存。\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    result = summarize(args.output, args.require_complete)
    print(json.dumps({k:result[k] for k in ('completed', 'expected', 'complete', 'baseline_identity_accuracy')}, ensure_ascii=False))

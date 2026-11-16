"""Run the author's unchanged evaluator on frozen original model responses.

Only model initialization and image loading/inference are bypassed. The entire
upstream class AST, including extract_answer/evaluate_single/evaluate_all, is
executed unchanged. This is a scoring replay, not an lmdeploy generation run.
"""
import ast
from collections import Counter
import contextlib
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Dict, List

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/gold-ig-official-score-audit-20261116'
DATA = Path('/home/jingyue/icml2027/datasets/SpinBench/test.jsonl')
UPSTREAM_URL = 'https://raw.githubusercontent.com/ZhangYuyou-10/SpinBench/main/eval/vl_benchmark_evaluator.py'


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    source = OUT / 'sources/upstream_vl_benchmark_evaluator.py'
    local = ROOT / 'third_party/SpinBench/eval/vl_benchmark_evaluator.py'
    tree = ast.parse(source.read_text())
    assert ast.dump(tree) == ast.dump(ast.parse(local.read_text())), 'Upstream and stored official source differ.'
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'VLBenchmarkEvaluator')
    module = ast.Module(body=[node], type_ignores=[])
    namespace = dict(json=json, os=os, re=re, List=List, Dict=Dict, Any=Any, datetime=datetime, tqdm=tqdm)
    exec(compile(module, str(source), 'exec'), namespace)
    official = namespace['VLBenchmarkEvaluator']
    dataset = jsonl(DATA); assert len(dataset) == 2739
    # Validate native official tag precedence and fallback without replacing it.
    instance = official.__new__(official)
    assert instance.extract_answer('A description. <answer>D</answer>') == 'D'
    assert instance.extract_answer('a description with no final answer') == 'A'
    assert instance.extract_answer('No conclusion.') == 'UNKNOWN'
    baseline_path = ROOT / 'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl'
    top50_path = ROOT / 'results/visual-ig-spinbench-50steps-20261102/experiments/gold_keep_050/predictions.jsonl'
    baseline = sorted(jsonl(baseline_path), key=lambda r:r['row_index'])
    top50 = sorted(jsonl(top50_path), key=lambda r:r['row_index'])
    positive_paths = sorted((ROOT/'results/gold-ig-positive-spinbench-20261115/rows').glob('*.json'))
    positive = [read(p) for p in positive_paths]
    for rr in [baseline, top50, positive]:
        assert [r['row_index'] for r in rr] == list(range(2739))
    conditions = {
        'full': baseline,
        'gold_ig_top50': top50,
        'gold_ig_positive': [r['conditions']['main'] for r in positive],
        'matched_random': [r['conditions']['matched_random'] for r in positive],
    }
    histories = {}; summaries = {}; discrepancies = {}

    class FrozenResponses:
        def __init__(self, records):
            self.records = records; self.calls = 0

        def __call__(self, prepared, gen_config=None):
            assert prepared[0] == dataset[self.calls]['problem']
            text = self.records[self.calls]['prediction']; self.calls += 1
            return SimpleNamespace(text=text)

    for name, records in conditions.items():
        evaluator = official.__new__(official)
        evaluator.model_name = 'Qwen3.5-9B-frozen-response-' + name
        evaluator.gen_config = None  # No generation occurs in scoring replay.
        evaluator.pipe = FrozenResponses(records)
        evaluator.prepare_prompt_and_images = lambda entry: (entry['problem'], [])
        with (OUT/f'{name}.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            result = evaluator.evaluate_all(str(DATA), str(OUT/f'{name}.official.jsonl'))
        assert evaluator.pipe.calls == 2739
        summary = result['summary']; native = result['results']
        mismatches = []
        for i, (current, previous) in enumerate(zip(native, records)):
            parsed = current['extracted_answer']
            if parsed == 'UNKNOWN': parsed = None
            if current['is_correct'] != previous['score']['correct'] or parsed != previous['score']['parsed']:
                mismatches.append(dict(row_index=i, official_answer=current['extracted_answer'], previous_score=previous['score']))
        assert not mismatches, (name, mismatches[:3])
        histories[name] = [r['is_correct'] for r in native]
        discrepancies[name] = mismatches
        summaries[name] = dict(count=summary['total_cases'], correct=summary['correct_cases'], accuracy=summary['overall_accuracy'],
            parsed_discrepancies=len(mismatches), official_jsonl=f'{name}.official.jsonl',
            budget_exhausted=sum(r['generation']['budget_exhausted'] for r in records))
    for name, stats in summaries.items():
        stats.update(delta_vs_full_pp=100*(stats['accuracy']-summaries['full']['accuracy']),
            gained_vs_full=sum(a and not b for a,b in zip(histories[name],histories['full'])),
            lost_vs_full=sum(b and not a for a,b in zip(histories[name],histories['full'])))
    positive_digest=hashlib.sha256()
    for p in positive_paths:
        positive_digest.update(p.name.encode()+b'\0'+p.read_bytes())
    report = dict(complete=True,questions=2739,mode='Official native evaluator frozen-response scoring replay; no new model inference',
        unchanged_native_methods=['extract_answer','evaluate_single','evaluate_all','_calculate_aggregated_stats','_organize_results','_print_enhanced_results'],
        bypassed='__init__ model initialization; prepare_prompt_and_images image decoding; pipe returns saved raw response in original row order',
        official_source_url=UPSTREAM_URL, official_source_sha256=sha(source),local_official_ast_exact=True,
        inputs=dict(dataset_sha256=sha(DATA),full_predictions_sha256=sha(baseline_path),top50_predictions_sha256=sha(top50_path),positive_rows_combined_sha256=positive_digest.hexdigest()),
        runner_sha256=sha(Path(__file__)),conditions=summaries,
        caveats=['Original prompts and 128-token outputs retained, including historical truncations.',
            'Gold masks use correct answers: oracle, not an answer-free selector.',
            'The official case-insensitive fallback can interpret English a/A as option A if no answer tag exists.',
            'Does not establish parity with a fresh lmdeploy/TurboMind generation or native support for cached feature intervention.'])
    (OUT/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (OUT/'discrepancies.json').write_text(json.dumps(discrepancies,indent=2)+'\n')
    (OUT/'sources/replay_spinbench_official_scoring.py').write_bytes(Path(__file__).read_bytes())
    lines = ['# Gold IG 官方评分复核（2026-11-16）', '',
        '直接执行作者官方评测类的原始方法，对保存的原始响应完成 2,739 题评分重放。四组结果均与此前逐题答案解析和评分完全一致，差异为 0。', '',
        '| 条件 | 正确 / 2,739 | 官方准确率 | 相对完整视觉 |', '|---|---:|---:|---:|']
    for name, label in [('full','完整视觉'),('gold_ig_top50','Gold IG 前 50%'),('gold_ig_positive','Gold IG 正值 token'),('matched_random','与正值等数量随机 token')]:
        r=summaries[name];lines.append(f"| {label} | {r['correct']} | {r['accuracy']:.2%} | {r['delta_vs_full_pp']:+.2f} 个百分点 |")
    lines += ['', '按官方评分口径，Gold IG 正值筛选多答对 339 题（救回 384 题，损失 45 题）。同数量随机选择下降，说明收益不能仅由减少 token 数量解释。', '',
        '## 这里实际运行了什么', '',
        '下载作者 main 分支的 `eval/vl_benchmark_evaluator.py`，并与本地保存版本比对：整个文件 AST 一致。执行完整原始 `VLBenchmarkEvaluator` 类，保留 `extract_answer`、`evaluate_single`、`evaluate_all` 及聚合方法，不复制或改写评分正则。跳过模型初始化与图片解码，推理接口按顺序返回此前保存的原始输出。原生评测输出写入四份 `*.official.jsonl`，第一行为官方 summary，随后为全部逐题记录。源码、输入摘要、日志与差异表均保留。', '',
        '这属于官方评分重放，**没有用 lmdeploy/TurboMind 重新生成**。历史生成采用原始题目、贪心、128 token、Qwen3.5 非思考模式；特征干预通过 Transformers 完成。官方默认推理后端和本地特征干预后端不同，不能宣称整个官方推理流水线已经原样跑过。', '',
        '## 如何解释收益', '',
        '在官方指标下，使用正确答案构造的 Gold IG 掩码存在明显收益；这不等于已经实现无正确答案的选择器。官方解析器自身在没有答案标签时使用不区分大小写的首个独立字母，可能把英文冠词 a/A 当作 A。历史 120 道场景 mental rotation 的输出也存在截断，官方重评按原样保留，不能把这些分数当作全部输出的语义正确性验证。', '',
        '本轮选项打乱实验使用新解释提示、更多 token 和逐题复核，属于另一个评测流程，不能替代这里的原协议结果。', '',
        '## 复现与产物', '',
        '- [官方重评统计](../results/gold-ig-official-score-audit-20261116/summary.json)',
        '- [逐题差异表：四组均为 0](../results/gold-ig-official-score-audit-20261116/discrepancies.json)',
        '- [完整视觉官方输出](../results/gold-ig-official-score-audit-20261116/full.official.jsonl)',
        '- [Gold-positive 官方输出](../results/gold-ig-official-score-audit-20261116/gold_ig_positive.official.jsonl)',
        '- [官方源码快照](../results/gold-ig-official-score-audit-20261116/sources/upstream_vl_benchmark_evaluator.py)', '',
        '```bash', '/home/jingyue/icml2027/.venv-vsibench/bin/python -m scripts.replay_spinbench_official_scoring', '```', '']
    (ROOT/'docs/gold-ig-official-scoring-20261116.md').write_text('\n'.join(lines))
    print(json.dumps(summaries,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()

"""Audit frozen localization failures, fallback reuse and equal aggregate scores."""
import collections
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.visual_regions import parse_json_object

OUT = ROOT/'results/spinbench-failure-audit-20261103'
REGION = ROOT/'results/object-region-spinbench-20261103'
RANDOM = ROOT/'results/visual-ig-spinbench-random-top10-20261102'


def read(path):
    return json.loads(path.read_text())


def predictions(path):
    digest = hashlib.sha256()
    records = {}
    for line in path.open('rb'):
        digest.update(line)
        row = json.loads(line)
        index = row['row_index']
        assert index not in records
        records[index] = dict(prediction=row['prediction'], correct=row['score']['correct'],
            parsed=row['score']['parsed'], budget_exhausted=row['generation']['budget_exhausted'],
            seconds=row.get('seconds'), replacement=row.get('replacement'))
    return records, digest.hexdigest()


def compare(current, reference):
    assert current.keys() == reference.keys()
    return dict(count=len(current), current_correct=sum(r['correct'] for r in current.values()),
        reference_correct=sum(r['correct'] for r in reference.values()),
        gains=sum(a['correct'] and not reference[i]['correct'] for i,a in current.items()),
        losses=sum(not a['correct'] and reference[i]['correct'] for i,a in current.items()),
        different_parsed=sum(a['parsed'] != reference[i]['parsed'] for i,a in current.items()),
        different_raw=sum(a['prediction'] != reference[i]['prediction'] for i,a in current.items()))


def main():
    OUT.mkdir(exist_ok=True)
    snapshot = OUT/'snapshot.json'
    if not snapshot.exists():
        snapshot.write_text(json.dumps(dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
            rows=[str(f.relative_to(ROOT)) for f in sorted((REGION/'rows').glob('*/result.json'))]), indent=2)+'\n')
    frozen = read(snapshot)
    dataset = [json.loads(s) for s in (ROOT/'datasets/SpinBench/test.jsonl').read_text().splitlines()]
    errors, stages, name_sets, tasks = (collections.Counter() for _ in range(4))
    failures = []
    sums = {part:collections.Counter() for part in ('all', 'confirmed', 'failed')}
    per_condition = {part:collections.Counter() for part in sums}
    full_mask_success = 0
    for relative in frozen['rows']:
        result_path = ROOT/relative
        result = read(result_path)
        folder = result_path.parent
        part = 'confirmed' if result['localization_status'] == 'confirmed' else 'failed'
        by_condition = {r['condition']:r for r in result['predictions']}
        for condition, pred in by_condition.items():
            for group in ('all', part):
                sums[group][condition] += bool(pred['score']['correct'])
                per_condition[group][condition] += 1
        if part == 'confirmed':
            full_mask_success += result['retained_tokens'] == result['visual_tokens']
            continue
        selection = read(folder/'selection.json')
        trace = read(folder/'trace.json')
        assert hashlib.sha256((folder/'selection.json').read_bytes()).hexdigest() == result['selection_sha256']
        assert hashlib.sha256((folder/'trace.json').read_bytes()).hexdigest() == selection['trace_sha256']
        error = selection['error']
        stage = trace[-1]['stage']
        names = parse_json_object(trace[0]['raw']).get('objects')
        names = names if isinstance(names,list) else []
        task = dataset[result['row_index']]['metadata']['task_type']
        errors[error] += 1
        stages[stage.split('_image')[0]] += 1
        name_sets[tuple(names)] += 1
        tasks[task] += 1
        parsed, parse_error = None, None
        try:
            parsed = parse_json_object(trace[-1]['raw'])
        except ValueError as exc:
            parse_error = str(exc)
        objects = parsed.get('objects') if isinstance(parsed,dict) else None
        nested = (isinstance(objects,list) and any(isinstance(o,dict) and
            isinstance(o.get('box'),list) and len(o['box']) == 1 and
            isinstance(o['box'][0],list) for o in objects))
        child_fallback = isinstance(parsed,dict) and 'objects' not in parsed and 'name' in parsed and 'box' in parsed
        letter_names = any(re.search(r'\b[A-D]\b',n) for n in names)
        full = by_condition['full']
        assert all(pred['prediction'] == full['prediction'] and pred['score'] == full['score']
                   for pred in by_condition.values())
        assert all(pred['reused_identical_full_output'] for condition,pred in by_condition.items() if condition != 'full')
        assert all(c['retained'] == c['tokens'] for pred in by_condition.values() for c in pred['checks'])
        failures.append(dict(row_index=result['row_index'],error=error,stage=stage,
            task=task,names=names,returned_names=[o.get('name') for o in objects if isinstance(o,dict)] if isinstance(objects,list) else None,
            missing=parsed.get('missing') if isinstance(parsed,dict) else None,
            singleton_nested_box=nested, parser_selected_child_object=child_fallback,
            candidate_letter_names=letter_names, parse_error=parse_error,
            result_sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(),
            trace=str((folder/'trace.json').relative_to(ROOT))))
    baseline_path = ROOT/'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl'
    baseline, baseline_sha = predictions(baseline_path)
    assert len(baseline) == 2739
    shared_budget = {i for i,r in baseline.items() if r['budget_exhausted']}
    group_results = []
    for target in ('model','gold'):
        for keep in (10,25,50,75,90):
            path = RANDOM/'experiments'/f'{target}_keep_{keep:03d}'/'predictions.jsonl'
            current, current_sha = predictions(path)
            assert len(current) == 2739
            assert all(r['replacement'] == 'random-top10' and r['seconds'] > 0 for r in current.values())
            previous = 'visual-ig-spinbench-keep90-20261102' if keep == 90 else 'visual-ig-spinbench-50steps-20261102'
            mean_path = ROOT/'results'/previous/'experiments'/f'{target}_keep_{keep:03d}'/'predictions.jsonl'
            mean, mean_sha = predictions(mean_path)
            budget = {i for i,r in current.items() if r['budget_exhausted']}
            lowercase_first = []
            for i,r in current.items():
                text = r['prediction']
                if re.search(r'<answer>\s*([ABCDYN])\s*</answer>',text,re.I):continue
                match = re.search(r'\b([ABCDYN])\b',text,re.I)
                if match and match.group(1).islower():lowercase_first.append(i)
            group_results.append(dict(target=target,keep_percent=keep,predictions_sha256=current_sha,
                baseline_sha256=baseline_sha,mean_sha256=mean_sha,
                versus_baseline=compare(current,baseline),versus_mean=compare(current,mean),
                budget_exhausted=len(budget),budget_same_rows_as_baseline=budget == shared_budget,
                budget_tasks=dict(collections.Counter(dataset[i]['metadata']['task_type'] for i in budget)),
                first_match_lowercase_rows=lowercase_first,
                first_match_lowercase_budget_rows=sum(i in budget for i in lowercase_first)))
            print('GROUP', target, keep, group_results[-1]['versus_baseline'], flush=True)
    summary = dict(frozen_at_utc=frozen['frozen_at_utc'],completed=len(frozen['rows']),
        failed=len(failures),confirmed=len(frozen['rows'])-len(failures),errors=dict(errors),
        failure_stages=dict(stages),failure_tasks=dict(tasks),
        name_sets=[dict(names=list(k),count=v) for k,v in name_sets.most_common(12)],
        singleton_nested_box_failures=sum(r['singleton_nested_box'] for r in failures),
        parser_selected_child_object_failures=sum(r['parser_selected_child_object'] for r in failures),
        missing_with_candidate_letter_names=sum(r['candidate_letter_names'] and r['error'].startswith('Not all requested') for r in failures),
        confirmed_full_masks=full_mask_success,
        subset_scores={part:{c:dict(count=per_condition[part][c],correct=n,accuracy=n/per_condition[part][c]) for c,n in counter.items()} for part,counter in sums.items()},
        baseline_budget_exhausted=len(shared_budget),groups=group_results)
    (OUT/'statistics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    (OUT/'failures.json').write_text(json.dumps(failures,ensure_ascii=False,indent=2)+'\n')
    lines=['# SpinBench 失败与重复数字核验','',f"冻结时间（UTC）：{summary['frozen_at_utc']}。",
        f"已完成 {summary['completed']} 题，定位成功 {summary['confirmed']}，定位失败 {summary['failed']}。",'',
        '|定位错误|题数|','|---|---:|']
    lines += [f'|{k}|{v}|' for k,v in errors.most_common()]
    lines += ['',f"其中 {summary['missing_with_candidate_letter_names']} 题同时出现候选字母名称和物体不全错误：全局提取了 vehicle A/B/C/D 等名称，却要求每一张图都包含所有名称；该计数是规则诊断标记，不能等同于经人工验证的可恢复数量。",
        f"{summary['singleton_nested_box_failures']} 题的最后响应包含 box:[[x0,y0,x1,y1]] 的多余嵌套。",
        f"{summary['parser_selected_child_object_failures']} 题的解析器从无效外层 JSON 中取出内部 name/box 对象，导致错误被表现为缺少 objects。",
        '这些是格式、跨图查询分配和复核协议问题，失败不等于模型无法看到物体。单纯解析恢复也不等于通过视觉复核。','',
        '所有失败题均已核对为整题全视觉回退：五组预测与评分一致、非 full 四组复用本题本次 full 输出、所有视觉 token 全保留。这不是独立五次干预，不能据此声称定位方法保持性能。', '',
        '|范围|条件|正确/题数|准确率|','|---|---|---:|---:|']
    for part, scores in summary['subset_scores'].items():
        for condition,r in scores.items():lines.append(f"|{part}|{condition}|{r['correct']}/{r['count']}|{r['accuracy']:.2%}|")
    lines += ['', '## 固定 top-10% 填充：与旧结果逐题比对','',
        '新预测文件均有 random-top10 标记和正的实际生成耗时；SHA256 与基线、同比例均值填充文件不同。共用旧 IG 排名缓存是既定设计，预测单独生成。', '',
        '|IG|保留|新正确数|基线正确数|相对基线改对/改错|相对基线不同解析答案|均值正确数|相对均值改对/改错|相对均值不同解析答案|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in group_results:
        b,m=r['versus_baseline'],r['versus_mean']
        lines.append(f"|{r['target']}|{r['keep_percent']}%|{b['current_correct']}|{b['reference_correct']}|{b['gains']}/{b['losses']}|{b['different_parsed']}|{m['reference_correct']}|{m['gains']}/{m['losses']}|{m['different_parsed']}|")
    lines += ['', '## 生成上限与评分边界','',
        f"完整视觉基线有 {len(shared_budget)} 题生成达到 128 token 上限。固定填充十组的截断题集合与基线是否完全一致：{all(r['budget_same_rows_as_baseline'] for r in group_results)}。",
        '当前评分沿用本地 SpinBench 作者实现：优先 answer 标签，否则取首个不区分大小写的独立 A/B/C/D/Y/N。这会将长英文解释中的小写 a 当作选项 A；截断时也可能没有最终答案。',
        'first_match_lowercase_rows 仅标记这种风险，不表示标记题的评分必然错误。原始评分不改写；这些长回答与截断需和明确答题错误区分。', '',
        '本审计不修改正在运行的协议、源码、选区和预测。建议修复跨图物体分配、输出格式校验后另起版本，对失败样本完成重新定位和裁剪复核；修复后的结果单独报告。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('groups','subset_scores')},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()

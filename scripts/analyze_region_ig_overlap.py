#!/usr/bin/env python3
"""Compare frozen object-region indices with historical signed-IG rankings."""
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PERCENTS = (10, 25, 50, 75)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def ratio(a, b):
    return a / b if b else None


def summarize(rows):
    keys = ('tokens', 'selected', 'region', 'intersection', 'union', 'random_expected_intersection')
    out = {key: sum(row[key] for row in rows) for key in keys}
    out.update(images=len(rows), questions=len({r['row_index'] for r in rows}))
    out.update(selected_in_region=ratio(out['intersection'], out['selected']),
               region_covered=ratio(out['intersection'], out['region']),
               iou=ratio(out['intersection'], out['union']),
               region_fraction=ratio(out['region'], out['tokens']),
               random_selected_in_region=ratio(out['random_expected_intersection'], out['selected']),
               enrichment=ratio(out['intersection'], out['random_expected_intersection']))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/region-ig-overlap-20261103')
    parser.add_argument('--campaign', type=Path, default=ROOT / 'results/object-region-spinbench-20261103')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    snapshot_path = args.output / 'snapshot.json'
    cache = ROOT / 'results/visual-ig-spinbench-50steps-20261102/attributions'
    automatic = args.campaign.resolve() / 'rows'
    manual = ROOT / 'results/visual-region-spinbench-pilot-20261103'
    if snapshot_path.exists():
        snapshot = read(snapshot_path)
    else:
        sources = []
        for result_path in sorted(automatic.glob('*/result.json')):
            sources.append(dict(kind='automatic', result=str(result_path.relative_to(ROOT)),
                                result_sha256=sha(result_path)))
        for mapping_path in sorted(manual.glob('*_mapping.json')):
            sources.append(dict(kind='manual', mapping=str(mapping_path.relative_to(ROOT)),
                                mapping_sha256=sha(mapping_path)))
        snapshot = dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(), sources=sources)
        snapshot_path.write_text(json.dumps(snapshot, indent=2) + '\n')
    details, excluded, audit = [], [], []
    for source in snapshot['sources']:
        result = None
        if source['kind'] == 'automatic':
            result_path = ROOT / source['result']
            assert sha(result_path) == source['result_sha256'], result_path
            result = read(result_path)
            if result['localization_status'] != 'confirmed':
                excluded.append(dict(row_index=result['row_index'], status=result['localization_status']))
                continue
            mapping_path = result_path.parent / 'mapping.json'
            assert sha(mapping_path) == result['mapping_sha256'], mapping_path
            assert sha(result_path.parent / 'selection.json') == result['selection_sha256']
            assert read(result_path.parent / 'selection.json')['status'] == 'confirmed'
        else:
            mapping_path = ROOT / source['mapping']
            assert sha(mapping_path) == source['mapping_sha256'], mapping_path
        mapping = read(mapping_path)
        row_index = mapping['row_index']
        if result:
            assert mapping['confirmed'] and row_index == result['row_index']
        for target in ('model', 'gold'):
            ig_path = cache / target / f'{row_index:05d}.json'
            ig = read(ig_path)
            ig_sha = sha(ig_path)
            if result:
                assert ig_sha == result['ig_sha256'][target], ig_path
            assert ig['row_index'] == row_index and ig['target_mode'] == target
            assert ig['steps'] == 50
            assert ig['tokens_per_image'] == [im['tokens'] for im in mapping['images']]
            assert len(ig['scores']) == len(mapping['images'])
            audit.append(dict(kind=source['kind'], row_index=row_index, target=target,
                              mapping_sha256=sha(mapping_path), ig_sha256=ig_sha))
            for image_index, (image, scores) in enumerate(zip(mapping['images'], ig['scores'])):
                n = image['tokens']
                assert len(scores) == n and all(math.isfinite(v) for v in scores)
                region = set(image['kept_indices'])
                assert len(region) == image['retained'] == len(image['kept_indices'])
                assert region and all(0 <= j < n for j in region)
                if result:
                    objects = set().union(*(set(o['token_indices']) for o in image['objects']))
                    assert objects == region
                ranked = sorted(range(n), key=lambda j: (-scores[j], j))
                for percent in PERCENTS:
                    selected = set(ranked[:n * percent // 100])
                    intersection = selected & region
                    union = selected | region
                    details.append(dict(kind=source['kind'], row_index=row_index,
                        image_index=image_index, target=target, percent=percent, tokens=n,
                        selected=len(selected), region=len(region), intersection=len(intersection),
                        union=len(union), selected_in_region=ratio(len(intersection), len(selected)),
                        region_covered=ratio(len(intersection), len(region)),
                        iou=ratio(len(intersection), len(union)),
                        random_expected_intersection=len(selected)*len(region)/n,
                        selected_indices=sorted(selected), region_indices=sorted(region),
                        intersection_indices=sorted(intersection)))
    summaries = []
    for kind in ('automatic', 'manual'):
        for target in ('model', 'gold'):
            for percent in PERCENTS:
                rows = [r for r in details if (r['kind'], r['target'], r['percent']) == (kind, target, percent)]
                summaries.append(dict(kind=kind, target=target, percent=percent, **summarize(rows)))
    output = dict(frozen_at_utc=snapshot['frozen_at_utc'], excluded=excluded,
                  aggregation='micro: sum counts before dividing; each question-image is an observation',
                  ranking='signed IG descending, index ascending for ties; floor(N*p/100) per image',
                  summaries=summaries, audit=audit)
    (args.output/'statistics.json').write_text(json.dumps(output, indent=2)+'\n')
    (args.output/'token_indices.json').write_text(json.dumps(details, indent=2)+'\n')
    for filename, rows in [('summary.csv', summaries), ('per_image.csv', details)]:
        scalar_rows = [{k:v for k,v in row.items() if not isinstance(v, list)} for row in rows]
        with (args.output/filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(scalar_rows[0]))
            writer.writeheader()
            writer.writerows(scalar_rows)
    lines = ['# IG 与关键物体区域 token 重合核验', '',
        f"冻结时间：{snapshot['frozen_at_utc']}。后续重跑沿用 snapshot.json 的同一批已完成样本。", '',
        '选中命中率 = 交集 / IG 选中数；物体覆盖率 = 交集 / 物体区域数；IoU = 交集 / 并集。',
        '各指标先累计 token 数再相除。每张图单独按带符号 IG 降序取 floor(N×比例)，同分按原索引排序。', '',
        '自动定位排除失败后回退整图的样本；自动模型自审与人工复核分开报告。',
        'Gold-IG 使用正确答案，仅为分析对照。物体框相交 token 是粗粒度空间对应，并非特征语义归属。',
        '当前自动样本主要为数据集开头的汽车任务及三个预选关系问题，不能视为全量 SpinBench 的结论。', '',
        '|样本|IG|保留比例|题数/图数|交集/选中/物体|选中命中率|物体覆盖率|IoU|随机预期命中率|相对随机倍数|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"|{r['kind']}|{r['target']}|{r['percent']}%|{r['questions']}/{r['images']}|"
            f"{r['intersection']}/{r['selected']}/{r['region']}|{r['selected_in_region']:.2%}|"
            f"{r['region_covered']:.2%}|{r['iou']:.2%}|{r['random_selected_in_region']:.2%}|{r['enrichment']:.3f}×|")
    lines += ['', f'排除的自动定位失败样本：{len(excluded)}。', '',
        '随机预期：对每张图保持相同选中数量，均匀随机选 token，期望交集为 k×m/N，再累计。',
        'token_indices.json 保留逐图选中、物体区域及交集索引；per_image.csv 为逐图统计；statistics.json 保留校验摘要。', '',
        '复现：`python3 scripts/analyze_region_ig_overlap.py`。']
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(frozen_at_utc=output['frozen_at_utc'], excluded=excluded, summaries=summaries), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

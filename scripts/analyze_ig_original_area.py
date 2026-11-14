"""Measure original-image geometric footprint of frozen signed-IG token masks."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import mean,median

ROOT=Path(__file__).resolve().parents[1]
PERCENTS=(10,25,50,75)


def digest(raw):return hashlib.sha256(raw).hexdigest()
def read(path):
    raw=path.read_bytes();return json.loads(raw),digest(raw)

def footprint(indices,height,width,original_width,original_height):
    n=height*width
    assert len(set(indices))==len(indices) and all(0<=i<n for i in indices)
    if not indices:return dict(area_fraction=0.0,area_pixels=0.0,bbox_fraction=0.0,bbox_xyxy=None)
    xs=[i%width for i in indices];ys=[i//width for i in indices]
    x0,x1=min(xs),max(xs)+1;y0,y1=min(ys),max(ys)+1
    return dict(area_fraction=len(indices)/n,area_pixels=original_width*original_height*len(indices)/n,
        bbox_fraction=(x1-x0)*(y1-y0)/n,
        bbox_xyxy=[x0*original_width/width,y0*original_height/height,
                   x1*original_width/width,y1*original_height/height])

def quantile(values,q):
    ordered=sorted(values);pos=(len(ordered)-1)*q;lo=math.floor(pos);hi=math.ceil(pos)
    return ordered[lo]+(ordered[hi]-ordered[lo])*(pos-lo)

def summarize(items):
    ratios=[x['area_fraction'] for x in items];boxes=[x['bbox_fraction'] for x in items]
    return dict(images=len(items),questions=len(set(x['row_index'] for x in items)),
        mean_area_fraction=mean(ratios),median_area_fraction=median(ratios),
        min_area_fraction=min(ratios),max_area_fraction=max(ratios),
        token_weighted_area_fraction=sum(x['selected'] for x in items)/sum(x['tokens'] for x in items),
        pixel_weighted_area_fraction=sum(x['area_pixels'] for x in items)/sum(x['original_width']*x['original_height'] for x in items),
        mean_bbox_fraction=mean(boxes),median_bbox_fraction=median(boxes),
        bbox_p05=quantile(boxes,.05),bbox_p95=quantile(boxes,.95),
        bbox_whole_image_count=sum(x==1 for x in boxes),bbox_whole_image_fraction=sum(x==1 for x in boxes)/len(boxes))


def main():
    from PIL import Image
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/ig-original-image-area-20261103')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    cache=ROOT/'results/visual-ig-spinbench-50steps-20261102/attributions'
    campaign=ROOT/'results/object-region-spinbench-20261103'
    dataset=ROOT/'datasets/SpinBench/test.jsonl';raw=dataset.read_bytes()
    rows=[json.loads(x) for x in raw.decode().splitlines()];assert len(rows)==2739
    predictions={}
    for target in ['model','gold']:
        for p in PERCENTS:
            file=cache.parent/'experiments'/f'{target}_keep_{p:03d}'/'predictions.jsonl'
            predictions[target,p]={x['row_index']:x for x in map(json.loads,file.read_text().splitlines())}
            assert len(predictions[target,p])==2739
    config=json.loads((ROOT/'models/Qwen3.5-9B/config.json').read_text())
    merge=config['vision_config']['spatial_merge_size'];assert merge==2
    details=[];groups=defaultdict(list);tasks=defaultdict(list);sources=[];dimensions={};examples={}
    for i,row in enumerate(rows):
        folder=campaign/'rows'/f'{i:05d}';mapping,msha=read(folder/'mapping.json')
        result,rsha=read(folder/'result.json');assert msha==result['mapping_sha256']
        assert mapping['row_index']==result['row_index']==i and len(mapping['images'])==len(row['images'])
        for target in ['model','gold']:
            ig,isha=read(cache/target/f'{i:05d}.json')
            assert isha==result['ig_sha256'][target] and ig['row_index']==i and ig['target_mode']==target and ig['steps']==50
            sources.append(dict(row_index=i,target=target,mapping_sha256=msha,result_sha256=rsha,ig_sha256=isha))
            for j,(m,scores,path) in enumerate(zip(mapping['images'],ig['scores'],row['images'])):
                t,h,w=m['image_grid_thw'];assert t==1 and h%merge==w%merge==0
                h//=merge;w//=merge;n=h*w
                assert n==m['tokens']==ig['tokens_per_image'][j]==len(scores)
                assert all(math.isfinite(v) for v in scores)
                image_path=ROOT/'datasets/SpinBench'/path
                if path not in dimensions:
                    with Image.open(image_path) as image:dimensions[path]=image.size
                ow,oh=dimensions[path];ranked=sorted(range(n),key=lambda k:(-scores[k],k))
                for p in PERCENTS:
                    ids=ranked[:n*p//100]
                    original_check=predictions[target,p][i]['checks'][j]
                    assert original_check['tokens']==n and original_check['retained']==len(ids)
                    assert original_check['kept_indices']==ids, (i,j,target,p)
                    item=dict(row_index=i,image_index=j,target=target,percent=p,
                        task=row['metadata']['task_type'],image_path=path,original_width=ow,original_height=oh,
                        merged_grid_height=h,merged_grid_width=w,tokens=n,selected=len(ids),
                        **footprint(ids,h,w,ow,oh))
                    details.append(item);groups[target,p].append(item);tasks[item['task'],target,p].append(item)
                    if i in (0,1655,2000) and j==0:
                        examples[i,target,p]=dict(item,selected_indices=ids)
        if (i+1)%300==0:print(f'checked {i+1}/2739 questions',flush=True)
    summaries=[dict(target=t,percent=p,**summarize(groups[t,p])) for t in ['model','gold'] for p in PERCENTS]
    for p in PERCENTS:
        assert [x['area_fraction'] for x in groups['model',p]]==[x['area_fraction'] for x in groups['gold',p]]
    output=dict(created_at=datetime.now().isoformat(timespec='seconds'),questions=len(rows),
        question_image_instances=len(groups['model',10]),unique_image_paths=len(dimensions),dataset_sha256=digest(raw),
        script_sha256=digest(Path(__file__).read_bytes()),percentages=PERCENTS,
        definition='Original-image continuous-area union of selected uniform post-merger grid cells; no pixel rounding. Bbox includes gaps.',
        ranking='Frozen signed IG descending, original index ascending for ties; floor(N*p/100) within each image.',
        population='All 2739 questions including object-localization failures; image instances weighted equally in macro statistics.',
        spatial_limit='Grid footprint is not an exclusive semantic receptive field: encoded tokens contain contextual information.',
        exact_historical_masks_verified=True,summaries=summaries,
        by_task=[dict(task=k[0],target=k[1],percent=k[2],**summarize(v)) for k,v in sorted(tasks.items())])
    (args.output/'statistics.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    (args.output/'source_hashes.json').write_text(json.dumps(sources,indent=2)+'\n')
    (args.output/'examples.json').write_text(json.dumps(list(examples.values()),ensure_ascii=False,indent=2)+'\n')
    with (args.output/'per_image.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(details[0]));writer.writeheader();writer.writerows(details)
    lines=['# IG token 映射到原图的面积','',
        f'统计范围：{len(rows)} 题，{output["question_image_instances"]} 个题内图像实例，{len(dimensions)} 个图像路径。四档、两种目标的选中索引均与历史实验逐项核对。',
        '','保留面积为选中网格单元的并集，不包括网格之间的空隙；外接框面积包括空隙。',
        '每图合并后网格为 H×W，原图尺寸为 w×h。单元 (r,c) 映射为 [c·w/W,r·h/H,(c+1)·w/W,(r+1)·h/H]，每单元面积相等。',
        '因此同一比例下 Model-IG 与 Gold-IG 的面积相同，形状与位置不同；实际保留面积为 floor(N·p/100)/N。',
        '','|保留比例|网格并集面积（逐图平均）|Model-IG 外接框面积（逐图平均）|Gold-IG 外接框面积（逐图平均）|',
        '|---|---:|---:|---:|']
    lookup={(s['target'],s['percent']):s for s in summaries}
    for p in PERCENTS:
        a,b=lookup['model',p],lookup['gold',p]
        lines.append(f'|{p}%|{a["mean_area_fraction"]:.2%}|{a["mean_bbox_fraction"]:.2%}|{b["mean_bbox_fraction"]:.2%}|')
    lines+=['','|IG|保留比例|网格并集面积（按原图像素面积加权）|外接框中位数|外接框覆盖整图的比例|','|---|---:|---:|---:|---:|']
    for s in summaries:lines.append(f'|{s["target"]}|{s["percent"]}%|{s["pixel_weighted_area_fraction"]:.2%}|{s["median_bbox_fraction"]:.2%}|{s["bbox_whole_image_fraction"]:.2%}|')
    lines+=['','这里的“前 p%”按 IG 排名选取，非原序列前缀。并集面积略低于名义比例来自逐图向下取整，例如 96 个 token 取前 10% 实际是 9/96=9.375%。',
        '外接框很大不代表保留了框内全部信息；它可能包含大量已被替换的空隙。统计为模型编码后 token 的几何对应，不表示每个 token 只含该局部图像的信息。',
        'Gold-IG 使用正确答案，是 oracle 对照。面积分析不依赖物体框定位正确与否，未排除旧定位失败的样本。',
        '','逐图原尺寸、选中数、面积、外接框坐标见 per_image.csv；各任务汇总见 statistics.json；示例掩码见 examples.json。',
        '复现：`.venv-vsibench/bin/python scripts/analyze_ig_original_area.py`。']
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summaries,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()

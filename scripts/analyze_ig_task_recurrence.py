"""CPU-only recurrence analysis of frozen SpinBench signed-IG token rankings."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PERCENTS = (10, 25, 50, 75)
TARGETS = ("model", "gold")
FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
FIXED_PLOTS = [
    ("car_identity", 8, 12, "汽车身份比较"),
    ("face_identity", 15, 20, "人脸身份比较"),
    ("face_rotation_classification_own_perspective", 15, 20, "人脸自身视角旋转"),
    ("face_rotation_classification_viewer_perspective", 15, 20, "人脸观察者视角旋转"),
    ("infinigen_spatial_relation_grounding_left_right", 6, 6, "场景左右关系"),
    ("infinigen_rotation_selection_left_no_occlusion", 6, 6, "场景左视角选择"),
    ("infinigen_mental_rotation", 15, 15, "场景心理旋转"),
]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def seed(key):
    return int(sha(str(key).encode())[:8], 16)


def is_train(path):
    return seed("spinbench-ig-recurrence-v1:" + path) % 1000 < 700


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def as_json(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def top_indices(values, k):
    return np.lexsort((np.arange(len(values)), -values))[:k]


def cluster_ci(values, clusters, rng_seed):
    """Image-weighted mean, resampling co-question connected components."""
    grouped = defaultdict(list)
    for v, cluster in zip(values, clusters):
        grouped[cluster].append(float(v))
    # One giant connected component cannot provide an independent uncertainty estimate.
    if len(grouped) < 5:
        return None, None
    totals = np.array([sum(v) for v in grouped.values()])
    counts = np.array([len(v) for v in grouped.values()])
    rng = np.random.default_rng(rng_seed)
    draw = rng.integers(len(totals), size=(1500, len(totals)))
    means = totals[draw].sum(1) / counts[draw].sum(1)
    return tuple(float(x) for x in np.quantile(means, [.025, .975]))


def compact_summary(matrix, paths, components, task, h, w, target, percent, others):
    n = h * w
    k = n * percent // 100
    frequency = matrix.mean(0)
    border = np.array([i//w in (0,h-1) or i%w in (0,w-1) for i in range(n)])
    train = np.array([is_train(p) for p in paths], dtype=bool)
    test = ~train
    nhot = max(1, math.ceil(n * .05))
    all_peak = int(top_indices(frequency, 1)[0])
    out = dict(task=task, height=h, width=w, target=target, percent=percent,
               unique_images=len(paths), components=len(set(components[p] for p in paths)),
               selected_per_image=k, tokens=n, random_rate=k/n,
               peak_all_index=all_peak, peak_all_row=all_peak//w, peak_all_column=all_peak%w,
               peak_all_frequency=float(frequency[all_peak]), peak_all_lift=float(frequency[all_peak]/(k/n)),
               peak_on_border=bool(border[all_peak]), border_cell_fraction=float(border.mean()),
               selected_share_border=float(frequency[border].sum()/k),
               border_selection_lift=float((frequency[border].sum()/k)/border.mean()),
               train_images=int(train.sum()), test_images=int(test.sum()), hot_cells=nhot,
               train_hot_indices="", train_peak_index=None, test_peak_rate=None,
               test_hot_rate=None, test_hot_lift=None, test_hot_ci_low=None, test_hot_ci_high=None,
               test_components=len({components[p] for p, t in zip(paths, test) if t}),
               other_tasks_same_grid=0, other_task_equal_test_hot_rate=None,
               matched_test_images=0, matched_test_hot_difference=None,
               matched_test_ci_low=None, matched_test_ci_high=None,
               component_split_train_images=0, component_split_test_images=0,
               component_split_train_components=0, component_split_test_components=0,
               component_split_hot_rate=None, component_split_hot_lift=None,
               component_split_ci_low=None, component_split_ci_high=None)
    if train.sum() and test.sum():
        train_frequency = matrix[train].mean(0)
        hot = top_indices(train_frequency, nhot)
        peak = int(top_indices(train_frequency, 1)[0])
        hot_values = matrix[test][:, hot].mean(1)
        test_paths = [p for p, t in zip(paths, test) if t]
        ci = cluster_ci(hot_values, [components[p] for p in test_paths], seed((task, h, w, target, percent)))
        out.update(train_hot_indices=json.dumps(hot.tolist()), train_peak_index=peak,
                   test_peak_rate=float(matrix[test, peak].mean()),
                   test_hot_rate=float(hot_values.mean()), test_hot_lift=float(hot_values.mean()/(k/n)),
                   test_hot_ci_low=ci[0], test_hot_ci_high=ci[1])
        other_rates = []
        by_path = defaultdict(list)
        for other_task, (other_paths, other_matrix) in others.items():
            if other_task == task:
                continue
            other_test = np.array([not is_train(p) for p in other_paths], dtype=bool)
            if other_test.sum():
                other_rates.append(float(other_matrix[other_test][:, hot].mean()))
            for p, x in zip(other_paths, other_matrix):
                if not is_train(p):
                    by_path[p].append(float(x[hot].mean()))
        out['other_tasks_same_grid'] = len(other_rates)
        if other_rates:
            out['other_task_equal_test_hot_rate'] = float(np.mean(other_rates))
        matched_paths = [p for p in test_paths if p in by_path]
        own = {p: v for p, v in zip(test_paths, hot_values)}
        if matched_paths:
            differences = [own[p] - np.mean(by_path[p]) for p in matched_paths]
            ci = cluster_ci(differences, [components[p] for p in matched_paths], seed((task, target, percent, 'matched')))
            out.update(matched_test_images=len(matched_paths), matched_test_hot_difference=float(np.mean(differences)),
                       matched_test_ci_low=ci[0], matched_test_ci_high=ci[1])
    # Stronger holdout: all images connected through any question stay in one split.
    ct = np.array([is_train('component:' + components[p]) for p in paths], dtype=bool)
    cv = ~ct
    out.update(component_split_train_images=int(ct.sum()), component_split_test_images=int(cv.sum()),
               component_split_train_components=len({components[p] for p, t in zip(paths, ct) if t}),
               component_split_test_components=len({components[p] for p, t in zip(paths, cv) if t}))
    if ct.sum() and cv.sum():
        hot = top_indices(matrix[ct].mean(0), nhot)
        values = matrix[cv][:, hot].mean(1)
        ci = cluster_ci(values, [components[p] for p, t in zip(paths, cv) if t], seed((task, target, percent, 'components')))
        out.update(component_split_hot_rate=float(values.mean()), component_split_hot_lift=float(values.mean()/(k/n)),
                   component_split_ci_low=ci[0], component_split_ci_high=ci[1])
    return out


def font(size):
    return ImageFont.truetype(FONT, size)


def color(v):
    palette = [(242, 245, 250), (255, 202, 139), (240, 113, 65), (165, 25, 49)]
    v = max(0., min(1., float(v))) * (len(palette)-1)
    i = min(int(v), len(palette)-2)
    return tuple(round(a+(b-a)*(v-i)) for a, b in zip(palette[i], palette[i+1]))


def render_frequency(frequency, h, w, width=420, height=280, hot=None):
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    hot = set([] if hot is None else hot)
    for i, value in enumerate(frequency):
        r, c = divmod(i, w)
        xy = [round(c*width/w), round(r*height/h), round((c+1)*width/w)-1, round((r+1)*height/h)-1]
        draw.rectangle(xy, fill=color(value), outline='#bbc1cc')
        if i in hot:
            draw.rectangle(xy, outline='#132f75', width=3)
    return image


def overlay_mask(original, mask, h, w, size):
    base = original.convert('RGBA').resize(size, Image.Resampling.LANCZOS)
    layer = Image.new('RGBA', size)
    draw = ImageDraw.Draw(layer)
    for i in np.flatnonzero(mask):
        r, c = divmod(int(i), w)
        draw.rectangle([round(c*size[0]/w), round(r*size[1]/h), round((c+1)*size[0]/w)-1,
                        round((r+1)*size[1]/h)-1], fill=(246, 72, 39, 125), outline='white', width=1)
    return Image.alpha_composite(base, layer).convert('RGB')


def render(output, groups, matrices, summaries, rows):
    lookup = {(s['task'], s['height'], s['width'], s['target'], s['percent']): s for s in summaries}
    panels = []
    records = []
    for task, h, w, label in FIXED_PLOTS:
        key = (task, h, w)
        panel = Image.new('RGB', (990, 425), 'white')
        draw = ImageDraw.Draw(panel)
        draw.text((18, 8), label + ' · 前 10% 选中频率', font=font(24), fill='#172033')
        for col, target in enumerate(TARGETS):
            paths, matrix = matrices[key, target, 10]
            summary = lookup[task, h, w, target, 10]
            train_hot = json.loads(summary['train_hot_indices']) if summary['train_hot_indices'] else []
            x = 20 + col * 490
            draw.text((x, 48), f'{target.upper()} · {len(paths)} 张去重图 · {h}×{w}', font=font(19), fill='#172033')
            panel.paste(render_frequency(matrix.mean(0), h, w, hot=train_hot), (x, 83))
            draw.text((x, 372), f'最高频 {summary["peak_all_frequency"]:.1%}；随机 {summary["random_rate"]:.1%}', font=font(19), fill='#172033')
            draw.text((x, 398), f'蓝框：训练图片选出的 {summary["hot_cells"]} 个热点', font=font(16), fill='#506079')
        panel.save(output/f'{task}_frequency.png')
        panels.append(panel)
        # Fixed smallest row index in the image-level holdout, without choosing by effect.
        candidates = [r for r in groups[key] if not is_train(r['image_path'])]
        chosen = min(candidates or groups[key], key=lambda r: (r['row_index'], r['image_index']))
        path = ROOT/'datasets/SpinBench'/chosen['image_path']
        original = Image.open(path).convert('RGB')
        scale = min(420/original.width, 300/original.height)
        size = (max(1, round(original.width*scale)), max(1, round(original.height*scale)))
        card = Image.new('RGB', (1420, 420), 'white')
        d = ImageDraw.Draw(card)
        d.text((18, 8), f'{label} · 留出样例：题 {chosen["row_index"]} / 图 {chosen["image_index"]}', font=font(24), fill='#172033')
        d.text((18, 48), '原图', font=font(21), fill='#172033')
        card.paste(original.resize(size, Image.Resampling.LANCZOS), (18+(430-size[0])//2, 90+(300-size[1])//2))
        record = dict(task=task, row_index=chosen['row_index'], image_index=chosen['image_index'],
                      image_path=chosen['image_path'], image_sha256=sha(path.read_bytes()), grid=[h,w],
                      question=rows[chosen['row_index']]['problem'])
        for col, target in enumerate(TARGETS, 1):
            mask = chosen['masks'][target][0]
            x = 18+col*470
            d.text((x, 48), f'{target.upper()} 实际前 10%（非累计频率）', font=font(20), fill='#172033')
            card.paste(overlay_mask(original, mask, h, w, size), (x+(430-size[0])//2, 90+(300-size[1])//2))
            record[target] = np.flatnonzero(mask).tolist()
        card.save(output/f'{task}_example.png')
        records.append(record)
    sheet = Image.new('RGB', (1980, 100+425*math.ceil(len(panels)/2)), '#edf1f6')
    d = ImageDraw.Draw(sheet)
    d.text((22, 8), 'SpinBench：同任务同网格位置被 IG 前 10% 反复选中的频率', font=font(30), fill='#172033')
    d.text((22, 53), '同一图片在任务内先平均，再对图片等权。跨图片的同一索引表示同一空间位置，不代表同一物体。', font=font(21), fill='#506079')
    for x in range(220):
        d.line([(1700+x,65),(1700+x,76)],fill=color(x/219))
    d.text((1700,78),'0%',font=font(14),fill='#506079')
    d.text((1880,78),'100%',font=font(14),fill='#506079')
    for i, panel in enumerate(panels):
        sheet.paste(panel, ((i%2)*990, 100+(i//2)*425))
    sheet.save(output/'frequency_overview.png')
    (output/'examples.json').write_text(json.dumps(records, ensure_ascii=False, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/ig-task-token-recurrence-20261103')
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    raw = (ROOT/'datasets/SpinBench/test.jsonl').read_bytes()
    rows = [json.loads(s) for s in raw.decode().splitlines()]
    geometry_path = ROOT/'results/ig-original-image-area-20261103/per_image.csv'
    geometry_raw = geometry_path.read_bytes()
    geometry = []
    with geometry_path.open() as f:
        for item in csv.DictReader(f):
            if item['target']=='model' and item['percent']=='10':
                for name in ('row_index', 'image_index', 'merged_grid_height', 'merged_grid_width', 'tokens'):
                    item[name] = int(item[name])
                geometry.append(item)
    by_question = defaultdict(list)
    for r in geometry:
        by_question[r['row_index']].append(r)
    assert len(rows)==len(by_question)==2739 and len(geometry)==7037
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        if parent[x]!=x:
            parent[x]=find(parent[x])
        return parent[x]
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:
            parent[max(a,b)]=min(a,b)
    for rs in by_question.values():
        for r in rs:
            union(rs[0]['image_path'], r['image_path'])
    components = {p:find(p) for p in parent}
    previous = json.loads((ROOT/'results/ig-original-image-area-20261103/source_hashes.json').read_text())
    expected_hash = {(s['row_index'],s['target']):s['ig_sha256'] for s in previous}
    cache = ROOT/'results/visual-ig-spinbench-50steps-20261102/attributions'
    hashes = []
    groups = defaultdict(list)
    repeated = defaultdict(list)
    for i, row in enumerate(rows):
        rs = sorted(by_question[i], key=lambda x:x['image_index'])
        assert len(rs)==len(row['images'])
        for target in TARGETS:
            path = cache/target/f'{i:05d}.json'
            data_raw = path.read_bytes()
            digest = sha(data_raw)
            assert digest==expected_hash[i,target], (i,target)
            data = json.loads(data_raw)
            assert data['row_index']==i and data['target_mode']==target and data['steps']==50
            hashes.append(dict(row_index=i,target=target,sha256=digest))
            for j,r in enumerate(rs):
                h,w=r['merged_grid_height'],r['merged_grid_width']
                assert r['image_path']==row['images'][j] and r['task']==row['metadata']['task_type']
                n=h*w
                scores=np.asarray(data['scores'][j], dtype=np.float64)
                assert len(scores)==n==data['tokens_per_image'][j]==r['tokens'] and np.isfinite(scores).all()
                ranked=top_indices(scores,n)
                masks=np.zeros((len(PERCENTS),n),dtype=np.uint8)
                for q,p in enumerate(PERCENTS):
                    masks[q,ranked[:n*p//100]]=1
                    assert masks[q].sum()==n*p//100
                if target=='model':
                    r['masks']={}
                    r['signs']={}
                r['masks'][target]=masks
                r['signs'][target]=[dict(positive_total=int((scores>0).sum()),zero_total=int((scores==0).sum()),
                                         selected_positive=int((scores[mask.astype(bool)]>0).sum()),
                                         selected_zero=int((scores[mask.astype(bool)]==0).sum())) for mask in masks]
        for r in rs:
            key=(r['task'],r['merged_grid_height'],r['merged_grid_width'])
            groups[key].append(r)
            repeated[r['image_path']].append(r)
        if (i+1)%400==0:
            print(f'verified {i+1}/2739 cached questions',flush=True)
    matrices={}
    for key,rs in groups.items():
        per_path=defaultdict(list)
        for r in rs:
            per_path[r['image_path']].append(r)
        paths=sorted(per_path)
        for target in TARGETS:
            mean_masks=np.stack([np.mean([r['masks'][target] for r in per_path[p]],axis=0) for p in paths])
            for q,percent in enumerate(PERCENTS):
                matrix=mean_masks[:,q,:]
                assert np.allclose(matrix.sum(1),key[1]*key[2]*percent//100)
                matrices[key,target,percent]=(paths,matrix)
    summaries=[]
    cells=[]
    roles=[]
    signs=[]
    for key,rs in sorted(groups.items()):
        task,h,w=key
        for target in TARGETS:
            for q,percent in enumerate(PERCENTS):
                paths,matrix=matrices[key,target,percent]
                others={ot:matrices[(ot,oh,ow),target,percent] for ot,oh,ow in groups if (oh,ow)==(h,w)}
                summary=compact_summary(matrix,paths,components,task,h,w,target,percent,others)
                summary['image_instances']=len(rs)
                summary['questions']=len({r['row_index'] for r in rs})
                summary['peak_all_raw_count']=sum(int(r['masks'][target][q,summary['peak_all_index']]) for r in rs)
                summaries.append(summary)
                signs.append(dict(task=task,height=h,width=w,target=target,percent=percent,image_instances=len(rs),
                                  fraction_selected_positive=float(np.mean([r['signs'][target][q]['selected_positive']/(h*w*percent//100) for r in rs])),
                                  fraction_selected_zero=float(np.mean([r['signs'][target][q]['selected_zero']/(h*w*percent//100) for r in rs])),
                                  fraction_tokens_positive=float(np.mean([r['signs'][target][q]['positive_total']/(h*w) for r in rs])),
                                  fraction_tokens_zero=float(np.mean([r['signs'][target][q]['zero_total']/(h*w) for r in rs]))))
                freq=matrix.mean(0)
                raw_count=np.sum([r['masks'][target][q] for r in rs],axis=0)
                others_freq=[om.mean(0) for ot,(op,om) in others.items() if ot!=task]
                other_freq=np.mean(others_freq,axis=0) if others_freq else None
                for i,v in enumerate(freq):
                    cells.append(dict(task=task,height=h,width=w,target=target,percent=percent,token_index=i,
                                      row=i//w,column=i%w,unique_images=len(paths),image_instances=len(rs),
                                      selected_occurrences=int(raw_count[i]),deduplicated_frequency=float(v),
                                      random_rate=summary['random_rate'],lift=float(v/summary['random_rate']),
                                      other_task_equal_frequency=float(other_freq[i]) if other_freq is not None else None))
                by_role=defaultdict(list)
                for r in rs:
                    by_role[r['image_index']].append(r)
                for role,rr in sorted(by_role.items()):
                    per_path=defaultdict(list)
                    for r in rr:
                        per_path[r['image_path']].append(r['masks'][target][q])
                    f=np.mean([np.mean(v,axis=0) for v in per_path.values()],axis=0)
                    peak=int(top_indices(f,1)[0])
                    roles.append(dict(task=task,height=h,width=w,target=target,percent=percent,image_index=role,
                                      unique_images=len(per_path),image_instances=len(rr),peak_index=peak,
                                      peak_frequency=float(f[peak]),frequency=json.dumps(f.tolist())))
    print(f'computed {len(groups)} task-grid groups and {len(cells)} position statistics',flush=True)
    pair_controls=[]
    for summary in summaries:
        if not summary['train_hot_indices']:
            continue
        task,h,w,target,p=(summary[k] for k in ('task','height','width','target','percent'))
        paths,matrix=matrices[(task,h,w),target,p]
        hot=json.loads(summary['train_hot_indices'])
        peak=summary['train_peak_index']
        own={path:v for path,v in zip(paths,matrix) if not is_train(path)}
        for ot,oh,ow in groups:
            if ot==task or (oh,ow)!=(h,w):
                continue
            op,om=matrices[(ot,oh,ow),target,p]
            other={path:v for path,v in zip(op,om) if path in own}
            common=sorted(other)
            if len(common)<10:
                continue
            difference=[float(own[path][hot].mean()-other[path][hot].mean()) for path in common]
            ci=cluster_ci(difference,[components[path] for path in common],seed((task,ot,target,p)))
            pair_controls.append(dict(task=task,other_task=ot,height=h,width=w,target=target,percent=p,
                                      matched_test_images=len(common),components=len({components[path] for path in common}),
                                      train_peak_index=peak,train_hot_indices=json.dumps(hot),
                                      own_peak_test_frequency=float(np.mean([own[path][peak] for path in common])),
                                      other_peak_test_frequency=float(np.mean([other[path][peak] for path in common])),
                                      own_hot_test_frequency=float(np.mean([own[path][hot].mean() for path in common])),
                                      other_hot_test_frequency=float(np.mean([other[path][hot].mean() for path in common])),
                                      paired_hot_difference=float(np.mean(difference)),ci_low=ci[0],ci_high=ci[1]))
    # Compare the literal same image/token across distinct questions, not just aligned positions.
    pair_buckets=defaultdict(lambda:defaultdict(list))
    within_task_buckets=defaultdict(lambda:defaultdict(list))
    repeated_details=[]
    stable=[]
    for path,rs in sorted(repeated.items()):
        if len({r['row_index'] for r in rs})<2:
            continue
        assert len({(r['merged_grid_height'],r['merged_grid_width']) for r in rs})==1
        n=rs[0]['tokens']
        for target in TARGETS:
            for q,p in enumerate(PERCENTS):
                k=n*p//100
                for a in range(len(rs)):
                    for b in range(a+1,len(rs)):
                        ra,rb=rs[a],rs[b]
                        if ra['row_index']==rb['row_index']:
                            continue
                        category='within_task' if ra['task']==rb['task'] else 'across_tasks'
                        # Exact duplicated question texts are reported separately.
                        prompt_equal=rows[ra['row_index']]['problem']==rows[rb['row_index']]['problem']
                        if prompt_equal:
                            category+='__same_prompt'
                        va,vb=ra['masks'][target][q],rb['masks'][target][q]
                        intersection=int(np.sum(va & vb))
                        jaccard=intersection/(2*k-intersection)
                        pair_buckets[target,p,category][path].append((intersection/k,jaccard,k/n))
                        if ra['task']==rb['task'] and not prompt_equal:
                            within_task_buckets[target,p,ra['task']][path].append((intersection/k,jaccard,k/n))
                by_task=defaultdict(list)
                for r in rs:
                    by_task[r['task']].append(r)
                for task,rr in by_task.items():
                    nq=len({r['row_index'] for r in rr})
                    if nq<3:
                        continue
                    f=np.mean([r['masks'][target][q] for r in rr],axis=0)
                    peak=int(top_indices(f,1)[0])
                    stable.append(dict(image_path=path,task=task,target=target,percent=p,questions=nq,
                                       unique_prompt_texts=len({rows[r['row_index']]['problem'] for r in rr}),
                                       tokens=n,selected_per_image=k,peak_index=peak,peak_frequency=float(f[peak]),
                                       cells_at_least_80_percent=int((f>=.8).sum()),
                                       cells_always_selected=int((f==1).sum()),frequency=json.dumps(f.tolist())))
    pair_summary=[]
    for (target,p,category),buckets in sorted(pair_buckets.items()):
        means=[]
        for path,values in buckets.items():
            v=np.mean(values,axis=0)
            means.append(v)
            repeated_details.append(dict(target=target,percent=p,category=category,image_path=path,pairs=len(values),
                                         overlap=float(v[0]),jaccard=float(v[1]),random_overlap=float(v[2])))
        v=np.mean(means,axis=0)
        ci=cluster_ci([m[0]-m[2] for m in means],[components[p] for p in buckets],seed((target,p,category)))
        pair_summary.append(dict(target=target,percent=p,category=category,images=len(buckets),
                                 pairs=sum(len(x) for x in buckets.values()),mean_overlap=float(v[0]),
                                 mean_jaccard=float(v[1]),mean_random_overlap=float(v[2]),
                                 overlap_excess_ci_low=ci[0],overlap_excess_ci_high=ci[1]))
    within_summary=[]
    for (target,p,task),buckets in sorted(within_task_buckets.items()):
        means=[np.mean(v,axis=0) for v in buckets.values()]
        v=np.mean(means,axis=0)
        within_summary.append(dict(task=task,target=target,percent=p,images=len(buckets),
                                   pairs=sum(len(x) for x in buckets.values()),mean_overlap=float(v[0]),
                                   mean_jaccard=float(v[1]),mean_random_overlap=float(v[2])))
    matched_repeat_summary=[]
    for target in TARGETS:
        for p in PERCENTS:
            same=pair_buckets[target,p,'within_task']
            different=pair_buckets[target,p,'across_tasks']
            common=sorted(same.keys() & different.keys())
            if not common:
                continue
            a=[float(np.mean(same[path],axis=0)[0]) for path in common]
            b=[float(np.mean(different[path],axis=0)[0]) for path in common]
            diff=np.asarray(a)-np.asarray(b)
            ci=cluster_ci(diff,[components[path] for path in common],seed((target,p,'same-cross')))
            matched_repeat_summary.append(dict(target=target,percent=p,images=len(common),
                                               within_task_overlap=float(np.mean(a)),across_tasks_overlap=float(np.mean(b)),
                                               paired_difference=float(diff.mean()),ci_low=ci[0],ci_high=ci[1]))
    write_csv(output/'task_grid_summary.csv',summaries)
    write_csv(output/'spatial_token_frequencies.csv',cells)
    write_csv(output/'image_role_summary.csv',roles)
    write_csv(output/'selection_sign_summary.csv',signs)
    write_csv(output/'same_image_pair_details.csv',repeated_details)
    write_csv(output/'same_image_pair_summary.csv',pair_summary)
    write_csv(output/'same_image_stable_tokens.csv',stable)
    write_csv(output/'same_image_within_task_summary.csv',within_summary)
    write_csv(output/'same_image_matched_repeat_summary.csv',matched_repeat_summary)
    write_csv(output/'same_image_task_pair_controls.csv',pair_controls)
    render(output,groups,matrices,summaries,rows)
    metadata=dict(created_at=datetime.now().isoformat(timespec='seconds'),questions=len(rows),
                  image_instances=len(geometry),unique_image_paths=len(repeated),task_grid_groups=len(groups),
                  tasks=len({k[0] for k in groups}),global_image_components=len(set(components.values())),
                  percentages=PERCENTS,targets=TARGETS,
                  definition='Selected by frozen signed IG ranking; not raw activation, attention, or shared token semantics.',
                  ranking='Signed IG descending; ties by original index; floor(N*p/100), per image.',
                  weighting='Average occurrences within task/image path first; then equal weight across unique paths.',
                  image_split='sha256 spinbench-ig-recurrence-v1:<image_path>, first 8 hex modulo 1000 <700 = train',
                  discovery='Top ceil(0.05*N) spatial cells in training images; evaluate same cells on heldout images.',
                  stronger_split='All images connected by any question assigned together using canonical component path and same hash.',
                  uncertainty='1500 bootstrap replicates of global co-question image components; no CI below 5 components. No multiple-testing claims.',
                  task_specific_control='Other tasks with identical grid, equal weight per other task; paired same-image heldout difference when available.',
                  repeat_pairs='Distinct question indices; same literal prompt separated; per-image pair means then image-equal average.',
                  limits='Spatial correspondence is approximate receptive-field interpretation. Image holdout may share scene/identity; component holdout is stronger but not guaranteed scene-disjoint.',
                  dataset_sha256=sha(raw),geometry_sha256=sha(geometry_raw),script_sha256=sha(Path(__file__).read_bytes()),
                  verified_cache_sha256=True,source_hashes=hashes,
                  summaries=summaries,pair_summary=pair_summary)
    (output/'statistics.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2,default=as_json)+'\n')
    headline=[s for s in summaries if s['target']=='model' and s['percent']==10 and s['unique_images']>=50]
    print(json.dumps(sorted(headline,key=lambda s:-(s['test_hot_lift'] or 0))[:16],ensure_ascii=False,indent=2,default=as_json),flush=True)
    print(json.dumps(pair_summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()

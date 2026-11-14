"""Render and document results from analyze_ig_task_recurrence.py."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from analyze_ig_task_recurrence import ROOT, color, font, overlay_mask

OUTPUT = ROOT/'results/ig-task-token-recurrence-20261103'
LABELS = {
    'car_identity': '汽车身份比较',
    'car_rotation_classification': '汽车旋转方向判断',
    'face_identity': '人脸身份比较',
    'face_rotation_classification_own_perspective': '人脸旋转（自身视角）',
    'face_rotation_classification_viewer_perspective': '人脸旋转（观察者视角）',
    'infinigen_spatial_relation_grounding_left_right': '场景左右关系',
    'infinigen_spatial_relation_grounding_far_near': '场景远近关系',
    'infinigen_mental_rotation': '场景心理旋转',
}
TASKS = ['car_identity', 'face_identity', 'face_rotation_classification_own_perspective',
         'face_rotation_classification_viewer_perspective', 'infinigen_spatial_relation_grounding_left_right',
         'infinigen_mental_rotation']


def read_csv(name):
    return list(csv.DictReader((OUTPUT/name).open()))


def pct(x):
    return '—' if x is None or x == '' else f'{float(x):.2%}'


def main():
    stats_raw = (OUTPUT/'statistics.json').read_bytes()
    stats = json.loads(stats_raw)
    lookup = {(s['task'],s['target'],s['percent']):s for s in stats['summaries']
              if s['task'] in LABELS}
    repeats = read_csv('same_image_within_task_summary.csv')
    matched = read_csv('same_image_matched_repeat_summary.csv')
    controls = read_csv('same_image_task_pair_controls.csv')
    stable = read_csv('same_image_stable_tokens.csv')
    # Explicitly illustrative high-stability example, chosen after discovery.
    example = next(r for r in stable if r['image_path']=='images/infinigen_7a9b284a33.png'
                   and r['task']=='infinigen_mental_rotation' and r['target']=='model' and r['percent']=='10')
    f = np.array(json.loads(example['frequency']))
    always = np.flatnonzero(f==1).tolist()
    original_path = ROOT/'datasets/SpinBench'/example['image_path']
    original = Image.open(original_path).convert('RGB')
    size = (350,350)
    canvas = Image.new('RGB',(1320,480),'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((18,8),'同一张图在 8 个不同问题中：哪些 token 始终进入 Model-IG 前 10%？',font=font(26),fill='#172033')
    draw.text((18,48),'探索性高稳定样例；每次选 22 / 225 个 token，其中 10 个在 8 / 8 次中被选中。',font=font(21),fill='#506079')
    draw.text((18,87),'原图',font=font(22),fill='#172033')
    canvas.paste(original.resize(size,Image.Resampling.LANCZOS),(18,122))
    draw.text((450,87),'8 次问题的选中频率',font=font(22),fill='#172033')
    base = original.convert('RGBA').resize(size,Image.Resampling.LANCZOS)
    layer = Image.new('RGBA',size)
    d = ImageDraw.Draw(layer)
    for i,v in enumerate(f):
        if v==0:
            continue
        r,c=divmod(i,15)
        d.rectangle([round(c*350/15),round(r*350/15),round((c+1)*350/15)-1,round((r+1)*350/15)-1],
                    fill=(*color(v),round(80+110*v)),outline='white')
    canvas.paste(Image.alpha_composite(base,layer).convert('RGB'),(450,122))
    draw.text((882,87),'8 / 8 次都选中的 10 格',font=font(22),fill='#172033')
    canvas.paste(overlay_mask(original,f==1,15,15,size),(882,122))
    canvas.save(OUTPUT/'same_image_repeated_example.png')
    dataset=[json.loads(x) for x in (ROOT/'datasets/SpinBench/test.jsonl').read_text().splitlines()]
    occurrences=[]
    for i,row in enumerate(dataset):
        if row['metadata']['task_type']==example['task']:
            for j,path in enumerate(row['images']):
                if path==example['image_path']:
                    data=json.loads((ROOT/'results/visual-ig-spinbench-50steps-20261102/attributions/model'/f'{i:05d}.json').read_text())
                    scores=data['scores'][j]
                    selected=sorted(range(len(scores)),key=lambda k:(-scores[k],k))[:22]
                    assert set(always).issubset(selected)
                    occurrences.append(dict(row_index=i,image_index=j,question=row['problem'],target_option=data['target_option'],selected_indices=selected))
    assert len(occurrences)==8 and len({x['question'] for x in occurrences})==8
    (OUTPUT/'same_image_repeated_example.json').write_text(json.dumps(dict(
        image_path=example['image_path'],image_sha256=hashlib.sha256(original_path.read_bytes()).hexdigest(),
        grid=[15,15],target='model',percent=10,selected_each_time=22,always_selected_indices=always,
        frequency=f.tolist(),occurrences=occurrences,
        selection_policy='Exploratory high-stability example chosen after seeing recurrence; not an unbiased prevalence estimate.'),
        ensure_ascii=False,indent=2)+'\n')
    lines=['# SpinBench：任务内高频 IG token 分析','',
           f'完成时间：{stats["created_at"]}。分析 {stats["questions"]} 题、{stats["image_instances"]} 个题内图像实例、{stats["unique_image_paths"]} 个图像路径，覆盖 {stats["tasks"]} 个任务、{stats["task_grid_groups"]} 个任务×网格分组。使用现有缓存，CPU 完成。',
           '',
           '发现了可重复的高归因 token 位置，也发现了同一张图在同一任务的多个问题下反复选中同一 token 的现象。部分热点有任务差异，但许多热点落在首尾、边缘或背景，当前不能把它们直接命名为某个物体，也不能据此认定增强它们会提高准确率。',
           '', '## 统计定义与重复控制','',
           '- “高频”指最终视觉 token 的有符号 50 步 IG 排名前 p% 被选中的频率；p 为 10、25、50、75。这里没有采集逐层激活，不能称为神经元激活次数。',
           '- 每图独立选 floor(N×p/100) 个 token，IG 从高到低，平分按原索引排序；Model 与 Gold 分开。Gold 使用正确答案，是 oracle 对照。',
           '- 跨图片仅比较相同合并网格的同一空间位置。token 索引从 0 开始，按行展开；下表“行、列”从 1 开始。不同图片的 token #299 不代表同一个语义对象。',
           '- 同一任务内先对同一图像路径的多次选择取均值，再对去重图像等权。表中的原始次数另外保留；分母不同，不能把去重频率直接乘原始实例数。',
           '- 随机预期为 floor(N×p/100)/N。不同网格不可直接使用名义 10% 作精确预期。',
           '- 所有 5478 份 IG 缓存 SHA256 均与此前已核验历史掩码的面积分析一致。未改动缓存、模型或运行中的 V 增强实验源码。',
           '', '## 哪些位置反复出现','',
           '以下为 Model-IG 前 10% 的描述统计。最高频位置是在全部数据上寻找的，因此下一节另外提供留出验证。',
           '', '|任务|去重图像|token / 行列|原始选中次数|去重选中频率|随机预期|Gold 同位置频率|',
           '|---|---:|---|---:|---:|---:|---:|']
    frequencies = read_csv('spatial_token_frequencies.csv')
    cell_lookup={(r['task'],r['target'],int(r['percent']),int(r['token_index'])):r for r in frequencies}
    for task in TASKS:
        s=lookup[task,'model',10]
        gold=cell_lookup[task,'gold',10,s['peak_all_index']]
        lines.append(f'|{LABELS[task]}|{s["unique_images"]}|#{s["peak_all_index"]} / ({s["peak_all_row"]+1},{s["peak_all_column"]+1})|{s["peak_all_raw_count"]}/{s["image_instances"]}|{pct(s["peak_all_frequency"])}|{pct(s["random_rate"])}|{pct(gold["deduplicated_frequency"])}|')
    lines += ['', '![固定任务的空间频率](frequency_overview.png)',
              '', '图中颜色为 0–100% 的统一选中频率；蓝框为训练图片上发现的热点位置（空间格子的前 5%，向上取整），不是每张图都必然选中。展示的七个任务包括旋转选择这个弱重复对照。',
              '', '## 留出验证：是否只在当前图片上成立','',
              '固定图片路径哈希划分约 70% 发现集与 30% 留出集；相同图片不跨集合。训练集上选频率最高的 ceil(0.05N) 个格子，然后只在留出集测量这些格子的平均选中频率。这里的“热点 5%”用于发现重复位置，与 IG 前 10% 的掩码定义不同。',
              '', '|任务|留出图像|训练所选最高频格在留出集的频率|热点平均频率|相对随机倍数|按共题图片连通分量留出：图像数 / 热点频率|',
              '|---|---:|---:|---:|---:|---|']
    for task in TASKS:
        s=lookup[task,'model',10]
        component=f'{s["component_split_test_images"]} / {pct(s["component_split_hot_rate"])}'
        lines.append(f'|{LABELS[task]}|{s["test_images"]}|{pct(s["test_peak_rate"])}|{pct(s["test_hot_rate"])}|{s["test_hot_lift"]:.2f}×|{component}|')
    lines += ['', '图片留出仍可能共享场景或人物。另把任一题中共同出现的图片连成分量，整个分量分配到同一集合，提供更严格的对照。汽车主要任务的图片均连接成一个大分量，无法做这种留出；人脸身份也只有 4 个分量，泛化证据较弱。人脸自身视角旋转有 12 个留出分量，热点频率仍为 18.72%；观察者视角旋转有 6 个留出分量，热点频率为 33.33%。两者随机预期均为 10%。',
              '', '所有区间为 1500 次共题连通分量 bootstrap；不足 5 个分量不提供区间。未作多重比较校正，任务差异应作为探索性结果。分量划分也不保证渲染场景或人物完全独立。',
              '', '## 同一张图片上的同一个 token','',
              '对同一路径、不同题号且题干文字不同的两次使用，计算重合率 |A∩B|/k，每次选 k 个 token。这个数不是 Jaccard；先在同图的题对之间平均，再对图像等权。题干相同的题对单独保存在原始表里：题干相同不代表其他图片或输入完全相同。',
              '', '|任务 / Model-IG 前 10%|有重复的图像|题对数|同图 token 重合率|随机预期|',
              '|---|---:|---:|---:|---:|']
    for task in ['car_rotation_classification','car_identity','face_identity','infinigen_spatial_relation_grounding_left_right','infinigen_spatial_relation_grounding_far_near','infinigen_mental_rotation']:
        r=next(r for r in repeats if r['task']==task and r['target']=='model' and r['percent']=='10')
        lines.append(f'|{LABELS[task]}|{r["images"]}|{r["pairs"]}|{pct(r["mean_overlap"])}|{pct(r["mean_random_overlap"])}|')
    lines += ['', '**进一步固定比较人群：241 张同时具有同任务题对、跨任务题对的图片。** 下表对每张图先分别平均两类题对，再对这批相同图片平均；两列使用同一批图像，避免图像构成不同造成混淆。',
              '', '|IG 目标|选择比例|同任务、不同问题|跨任务|同图配对差值（百分点）|',
              '|---|---:|---:|---:|---:|']
    for r in matched:
        lines.append(f'|{r["target"]}|{r["percent"]}%|{pct(r["within_task_overlap"])}|{pct(r["across_tasks_overlap"])}|{100*float(r["paired_difference"]):+.2f}|')
    r=next(x for x in matched if x['target']=='model' and x['percent']=='10')
    lines += ['', f'Model 前 10% 的配对差值为 +{100*float(r["paired_difference"]):.2f} 个百分点，分量 bootstrap 区间为 [{100*float(r["ci_low"]):.2f}, {100*float(r["ci_high"]):.2f}]。这支持 token 选择与任务相关；题中其他图片、图片角色、目标答案也可能变化，不能把差异完全归因于题干语义。',
              '', '## 任务差异的配对样例','',
              '以人脸身份任务训练图片发现的热点，比较两种任务共同使用的留出图片，固定图片内容：',
              '', '|相同留出图像 / Model 前 10%|图像数|token #299 在身份任务的频率|在另一任务的频率|身份热点整体频率差|',
              '|---|---:|---:|---:|---:|']
    for other in ['face_rotation_classification_own_perspective','face_rotation_classification_viewer_perspective']:
        r=next(r for r in controls if r['task']=='face_identity' and r['other_task']==other and r['target']=='model' and r['percent']=='10')
        lines.append(f'|身份 vs {LABELS[other]}|{r["matched_test_images"]}|{pct(r["own_peak_test_frequency"])}|{pct(r["other_peak_test_frequency"])}|{100*float(r["paired_hot_difference"]):+.2f} pp|')
    lines += ['', '这些人脸配对子集只有 2 个共题连通分量，样本有限，以上为描述性差异。所有相同网格的跨任务对照、同图配对控制详见 CSV。',
              '', '## 一个可逐题核对的重复样例','',
              f'图片 `{example["image_path"]}` 在场景心理旋转任务的 8 个不同题干下，每次取 22 个 token，其中以下 10 个在 8/8 次都入选：',
              '', '`'+', '.join(map(str,always))+'`',
              '', '![同图跨问题重复 token](same_image_repeated_example.png)',
              '', '此例是看到统计结果后选出的高稳定样例，用来证明“确有一些完全相同的图像 token 被反复选中”，不用于估计总体普遍程度。逐题编号、题干、选择目标、每次 22 个索引及原图摘要见 same_image_repeated_example.json。',
              '', '## 高频位置意味着什么','',
              '人脸任务中许多高频格位于边缘。人脸身份任务的边缘格占全部格子的 22%，却承载前 10% 选中集合的 31.57%；观察者视角旋转为 36.54%。已查看的原图样例中，部分高频位置对应背景或图像角落。',
              '', '![人脸身份留出样例](face_identity_example.png)',
              '', '最终视觉 token 已包含上下文，位于背景的格子也可能编码全图信息。因此目前可提出“边缘/序列首尾的全局信息汇聚位置”这一待检验假设；尚不能确认是 attention sink、特殊物体部位或固定任务专家 token。主要示例任务前 10% 的入选分数均为正值，未发现由零分并列、按索引打破平局造成这些热点。',
              '', '构造后续增强实验时，可比较训练集发现的任务热点、相同网格的跨任务通用热点、同数量随机位置，再在留出场景上验证准确率。频率与增强有效性是两项不同的证据，当前分析没有新增准确率实验。',
              '', '## 文件与复现','',
              '- task_grid_summary.csv：149 个任务×网格、两种 IG、四档比例的汇总、留出表现和配对控制。',
              '- spatial_token_frequencies.csv：每个空间 token 的原始次数、去重频率与随机预期。',
              '- image_role_summary.csv：按题内图像序号拆分，检查参考图和候选图混合的影响。',
              '- selection_sign_summary.csv：IG 正值、零值与入选分数符号核验。',
              '- same_image_pair_summary.csv、same_image_pair_details.csv：同图题对全体汇总和逐图结果。',
              '- same_image_within_task_summary.csv：同图、同任务、不同题干的重复统计。',
              '- same_image_matched_repeat_summary.csv：241 张相同图片上的同任务/跨任务配对比较。',
              '- same_image_task_pair_controls.csv：训练热点在共同留出图片上的任务配对比较。',
              '- same_image_stable_tokens.csv：同一张图、同一任务至少出现 3 题时的各 token 频率。',
              '- statistics.json：完整协议、原始来源 SHA256 与统计结果；examples.json：固定任务的留出图例。',
              '', '```bash',
              '.venv-vsibench/bin/python scripts/analyze_ig_task_recurrence.py',
              '.venv-vsibench/bin/python scripts/report_ig_task_recurrence.py',
              '```',
              '', f'本报告 statistics.json 的 SHA256：`{hashlib.sha256(stats_raw).hexdigest()}`。',
              '']
    (OUTPUT/'report.md').write_text('\n'.join(lines))
    doc=ROOT/'docs/ig-task-token-recurrence-20261103.md'
    doc.write_text('# SpinBench 任务内重复高归因 token（2026-11-03）\n\n'
                   '完整结果、统计定义、同图配对控制和图例见[分析报告](../results/ig-task-token-recurrence-20261103/report.md)。\n\n'
                   '已完成全部 2739 题的 CPU 缓存分析，覆盖 53 个任务、4441 张去重图片，比例为 10/25/50/75%，Model 与 Gold 分开。\n\n'
                   'Model 前 10% 中，人脸身份任务 #299 的去重频率为 83.82%，场景心理旋转 #224 为 86.00%；分别随机预期为 10.00%、9.78%。\n\n'
                   '在固定的 241 张图片上，同任务换问题的前 10% 选择重合率为 39.35%，跨任务为 27.70%。这说明存在任务相关的重复模式；统计的是高归因选择频率，未测量神经元激活，也未证明增强可改善准确率。\n\n'
                   '边缘和背景热点需要单独控制。汽车和部分人脸数据的共题连通分量较少，跨场景泛化证据有限。没有占用额外 GPU，也没有修改正在运行的 V 增强实验。\n')
    print(str(OUTPUT/'report.md'))
    print('literal repeated-image tokens:',always)


if __name__=='__main__':
    main()

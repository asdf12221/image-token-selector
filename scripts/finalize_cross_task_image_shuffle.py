"""Publish an audited screening and held-out confirmation experiment."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_visual_ig_ablation import write_json


def table(groups,limit=None):
    lines=['| Benchmark / 任务 | N | 场景簇 | 原始准确率 | 打乱均值 | 损失（百分点） | 95% CI | 三种子损失 |',
        '|---|---:|---:|---:|---:|---:|---|---|']
    for r in groups[:limit]:
        ci=r['loss_ci95_pp'];cit=f'[{ci[0]:+.2f}, {ci[1]:+.2f}]'if ci else'单簇，无法估计'
        seeds=', '.join(f'{v:+.2f}'for v in r['loss_by_seed_pp'].values())
        lines.append(f'| {r["task"]} / {r["stratum"]} | {r["n"]} | {r["clusters"]} | {100*r["baseline"]:.2f}% | {100*r["shuffle_mean"]:.2f}% | **{r["loss_pp"]:+.2f}** | {cit} | {seeds} |')
    return lines


def main(out):
    manifest=json.loads((out/'manifest.json').read_text())
    summaries={};audits={};sensitivities={}
    for phase in ['screen','confirm']:
        summaries[phase]=json.loads((out/f'{phase}_summary.json').read_text())
        audits[phase]=json.loads((out/f'{phase}_audit.json').read_text())
        sensitivities[phase]=json.loads((out/f'{phase}_terminal_sensitivity.json').read_text())
        assert summaries[phase]['complete']and audits[phase]['complete']and audits[phase]['passed']and sensitivities[phase]['complete']
        launch=json.loads((out/f'{phase}_launcher.json').read_text())
        assert 1<=len(launch['workers'])<=4 and all(w['returncode']==0 for w in launch['workers'])
    selection=json.loads((out/'confirmation_selection.json').read_text())
    assert selection['plan_sha256']==hashlib.sha256((out/'confirm_plan.json').read_bytes()).hexdigest()
    screen=[r for r in summaries['screen']['groups']if r['metric']=='accuracy']
    confirm=[r for r in summaries['confirm']['groups']if r['metric']=='accuracy']
    total=sum(s['outputs']for s in summaries.values());primary=confirm[0]
    relative=out.relative_to(ROOT)
    lines=['# Image token 打乱：跨空间与视觉任务实验（2026-11-16 启动）','',
        f'完成 11 个 benchmark、{len(manifest["groups"])} 个任务分层的筛查：{summaries["screen"]["completed"]:,} 题；随后在 {len(confirm)} 个有独立留出数据的任务分层上复测 {summaries["confirm"]["completed"]:,} 题。每题为原始顺序加三个独立打乱种子，共 {total:,} 条主实验输出。全程最多使用 GPU 0–3 四张卡。','',
        f'在本次独立复测中，点估计损失最大的是 **{primary["task"]} / {primary["stratum"]}**：原始 {100*primary["baseline"]:.2f}% → 打乱均值 {100*primary["shuffle_mean"]:.2f}%，下降 **{primary["loss_pp"]:.2f} 个百分点**。任务间置信区间重叠时，不支持宣称其显著超过所有其他任务。以下排名限于实际覆盖的任务、模型和干预位置。','',
        '## 独立图片 / 已知场景复测','',
        '任务分层由筛查结果选择；题目按事先固定的随机顺序选取，不依据个别题的正确性筛选。所有复测图片的解码像素哈希，以及可获得的场景标识，均与同一 benchmark 的全部筛查题隔离。筛查和复测结果分别报告，避免把发现阶段的最高点估计当作无偏估计。','']
    lines+=table(confirm)
    lines+=['','损失 = 原始准确率 − 三种子平均准确率。95% 区间是按共享图片 / 已知场景连通分量配对 bootstrap（2,000 次），条件于这三个固定种子；不包含新种子的全部不确定性，也不是 112 类任务的同时置信区间。三种子列帮助区分种子波动。','',
        '## 筛查中损失最大的 20 个任务','',
        '多数分层最多 32 题；筛查排名有小样本和多重比较带来的偏高风险，主要用于选择复测任务。','']
    lines+=table(screen,20)
    lines+=['','## 实际覆盖','',
        '| Benchmark | 分层数 | 筛查题数 | 内容 |','|---|---:|---:|---|']
    descriptions={
        'cv_bench':'计数、二维关系、深度、距离',
        'blink':'14 类视觉任务：跨图对应、计数、拼图、定位、风格、相似性、深度、反射率、空间关系、IQ 等',
        'embspatial':'室内场景的上、下、左、右、近、远',
        'mmsi_bench':'属性、测量、多视角推理、相机 / 物体运动、物体 / 相机 / 区域位置关系',
        'spinbench':'身份、标准视角、旋转分类、心理旋转、遮挡、静态 / 动态关系、空间变换',
        'mindcube_tinybench':'线性 / 正交、多观察者和物体参照、同时 / 顺序 / 旋转',
        'ssi_bench':'高度、角度、尺度、距离、面积、体积、多视图几何、图跳数、环长、多视图拓扑',
        'spacecast':'L1 感知、L2 移动 / 旋转 / 删除、L3 坐标旋转；方向、距离、遮挡、依附',
        'multihopspatial':'1 / 2 / 3 跳 × ego / exo；选择与定位',
        '3dsrbench':'高度、位置、朝向、多物体距离 / 朝向 / 平行 / 视点',
        'mmvp':'细粒度视觉区分，成对抽样并另计整对准确率'}
    for task in manifest['tasks']:
        groups=[g for g in manifest['groups']if g['task']==task]
        lines.append(f'| {task} | {len(groups)} | {sum(g["screen_count"]for g in groups)} | {descriptions[task]} |')
    lines+=['','## 干预和生成协议','',
        '模型是本地 Qwen3.5-9B，BF16、SDPA、greedy、关闭 thinking，每张图最多 1,048,576 像素。视觉编码器及 merger 正常处理原图，随后在**每张图内部**打乱完整特征向量，重新填入原有的 LLM 图像位置。图片之间不交换 token；文本、图片顺序、位置 ID、特征值和 token 数量均保持实验协议规定的原样。','',
        '三个随机种子为 20261117 / 20261118 / 20261119，置换由 benchmark、原始行号、图号和种子共同确定，不依赖 GPU 或调度顺序。原始与打乱条件共享原图生成的同一批视觉特征。每个置换均用逆置换检查，逐元素精确恢复原特征。各 worker 在每个 benchmark 的首题额外运行原图直接推理，验证其生成 token 与缓存原始特征条件完全一致。','',
        '起始生成预算 512 token；仅在用尽预算时从头重跑至 2,048 token。保留两次尝试，不丢弃难题、答错题或截断题。使用本地参考提示词和评分实现；SpinBench 额外要求 `<answer>X</answer>` 最终标签，以避免先前发现的正文字母误解析。','',
        'SSI exact accuracy 与 pairwise accuracy 分开，Multihop MCQ 与 Acc@50IoU 分开，MMVP 单题与整对准确率分开。3DSR 每个 qid 只取首个规范题，报告逐题准确率，**不是 circular 官方总分**。本实验分层抽样，不将汇总值冒充官方全量 benchmark 分数。外部 judge 任务、视频任务及尚未安装评分协议的任务未纳入。','',
        '## 完整性与答案解析审计','',
        '| 阶段 | 主输出 | 原图 / 缓存一致性检查 | 重试输出数 | 最终截断输出数 | 空输出数 | 最终选项与原评分正确性分歧 |','|---|---:|---:|---:|---:|---:|---:|']
    for phase in ['screen','confirm']:
        a=audits[phase];cts=list(a['counts'].values());s=sensitivities[phase]
        lines.append(f'| {phase} | {summaries[phase]["outputs"]} | {len(a["native_parity_checks"])} | {sum(c.get("retries",0)for c in cts)} | {sum(c.get("truncated",0)for c in cts)} | {sum(c.get("empty",0)for c in cts)} | {len(s["correctness_disagreements"])} |')
    lines+=['','审计在 CPU 上重新加载原始数据，逐条重算原评分和归一化指标，重建提示词、重算解码图片哈希，检查 token 解码、EOS / 截断、配对覆盖、置换种子与哈希。全部检查通过。疑似输出异常保留在各阶段 audit JSON 中，不静默过滤。','',
        '另提供保守的最终选项敏感性分析：若末尾有明确选择，单独给参考评分器该字母；否则保留原评分。该分析不读取 gold 来选字母，不替换原结果，不冒充官方评分。它用于揭示长答案中正文选项被误抓的问题。','',
        '| 复测任务 | 原评分损失 / pp | 最终选项敏感性损失 / pp |','|---|---:|---:|']
    sensitivity_map={g['group_id']:g for g in sensitivities['confirm']['groups']}
    for r in confirm:
        lines.append(f'| {r["task"]} / {r["stratum"]} | {r["loss_pp"]:+.2f} | {sensitivity_map[r["group_id"]]["loss_pp"]:+.2f} |')
    lines+=['','截断敏感性保留所有题：将最终仍用尽预算的输出视为未知正确性，允许其在完整生成后任意变为正确或错误。下表给出损失的保守范围；它不是置信区间。','',
        '| 复测任务 | 有截断的题数 | 截断正确性任意变化时的损失范围 / pp |','|---|---:|---|']
    for r in confirm:
        lo,hi=r['loss_bounds_if_truncated_outputs_resolved_pp']
        lines.append(f'| {r["task"]} / {r["stratum"]} | {r["truncated_rows"]} | [{lo:+.2f}, {hi:+.2f}] |')
    lines+=['','## 如何解释','',
        '设图像特征矩阵为 X，行置换矩阵为 P，干预后为 PX。PᵀP = I，因此特征向量集合、均值、XᵀX、奇异值和任意对 token 对称的聚合在数学上保持不变。实验测量的是模型利用这些特征的**序列排列与原位置对应**时受到的影响，而非直接删除视觉内容。','',
        '如果一个任务显著退步，可认为当前模型对该任务的有序 token 组织存在依赖。计数可能依赖局部聚合与重复目标分离，跨图点对应可能依赖位置和局部结构，但这些是机制假设；本实验单独不能区分位置错配、局部邻接破坏、线性注意力 / 卷积的顺序依赖等因素。','',
        '视觉编码器已经把位置及上下文信息写入特征，后期打乱保留了这些信息。因此，小损失不能证明“任务不需要空间信息”。原始准确率接近猜测或很低的任务还存在地板效应，不能据其下降小就称为鲁棒。N 很小或只有少数场景簇的结果需要更多独立场景。','',
        '## 数据与复现入口','',
        f'- [筛查全部任务表](../{relative}/screen_ranking.md)、[可排序 HTML](../{relative}/screen_ranking.html)、[CSV](../{relative}/screen_ranking.csv)。',
        f'- [独立复测表](../{relative}/confirm_ranking.md)、[可排序 HTML](../{relative}/confirm_ranking.html)、[CSV](../{relative}/confirm_ranking.csv)。',
        f'- [复测任务选择和跳过原因](../{relative}/confirmation_selection.json)、[固定协议及源码摘要](../{relative}/manifest.json)。',
        f'- [筛查审计](../{relative}/screen_audit.json)、[复测审计](../{relative}/confirm_audit.json)、[最终选项敏感性](../{relative}/confirm_terminal_sensitivity.json)。',
        f'- 全部逐题四条件原始输出、生成 token、置换检查：`{relative}/rows/<benchmark>/<row>.json`。','',
        f'![独立复测任务损失](../{relative}/confirm_top_losses.png)','',
        '```bash',
        'PY=/home/jingyue/icml2027/.venv-vsibench/bin/python',
        f'OUT={relative}',
        '$PY scripts/run_cross_task_image_shuffle.py setup --output "$OUT"',
        '$PY scripts/launch_cross_task_image_shuffle.py --output "$OUT" --gpus 0,1,2,3 --phase screen',
        '$PY scripts/report_cross_task_image_shuffle.py --output "$OUT" --phase screen --require-complete --plot',
        '$PY scripts/prepare_image_shuffle_confirmation.py --output "$OUT"',
        '$PY scripts/launch_cross_task_image_shuffle.py --output "$OUT" --gpus 0,1,2,3 --phase confirm',
        '$PY scripts/report_cross_task_image_shuffle.py --output "$OUT" --phase confirm --require-complete --plot',
        '$PY scripts/audit_cross_task_image_shuffle.py --output "$OUT" --phase screen --require-complete',
        '$PY scripts/audit_cross_task_image_shuffle.py --output "$OUT" --phase confirm --require-complete',
        '$PY scripts/finalize_cross_task_image_shuffle.py --output "$OUT"','```','',
        '复现新实验应使用新的输出目录；不要覆盖已有筛查、复测计划和逐题文件。']
    report=ROOT/'docs/cross-task-image-shuffle-20261116.md';report.write_text('\n'.join(lines)+'\n')
    navigation=ROOT/'README.md';text=navigation.read_text()
    entry='跨任务打乱：[image token 顺序敏感性实验](docs/cross-task-image-shuffle-20261116.md)，覆盖 11 个 benchmark、112 个任务分层及独立图片 / 已知场景复测。\n\n'
    if '(docs/cross-task-image-shuffle-20261116.md)'not in text:
        navigation.write_text(text.replace('## 目录\n',entry+'## 目录\n',1))
    scripts=['scripts/report_cross_task_image_shuffle.py','scripts/prepare_image_shuffle_confirmation.py',
        'scripts/audit_cross_task_image_shuffle.py','scripts/finalize_cross_task_image_shuffle.py']
    hashes={}
    for source in scripts:
        path=ROOT/source;hashes[source]=hashlib.sha256(path.read_bytes()).hexdigest()
        dest=out/'analysis_sources'/source;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
    write_json(out/'analysis_sources.json',hashes)
    write_json(out/'completion.json',dict(complete=True,screen_questions=summaries['screen']['completed'],
        confirm_questions=summaries['confirm']['completed'],outputs=total,max_gpus=4,
        report=str(report.relative_to(ROOT)),report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
        analysis_sources=hashes,top_confirmation_task=primary))
    print(report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output.resolve())

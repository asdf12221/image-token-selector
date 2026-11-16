"""Write the final Chinese report from audited completed evaluation artifacts."""
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/balanced-options-full-20261116'
NAMES = {'full':'完整视觉', 'frozen_gold_positive':'固定原 Gold-positive 掩码'}
STAGES = {'identity':'原顺序＋新解释协议', 'vote':'多顺序映射投票', 'reviewed':'逐题证据复核后'}


def main():
    s = json.loads((OUT/'summary.json').read_text())
    audit = json.loads((OUT/'audit.json').read_text())
    diagnostics = json.loads((OUT/'output_diagnostics.json').read_text())
    assert s['complete'] and audit['questions'] == 2739
    lines = ['# 多次打乱选项、完整输出与逐题复核（2026-11-16）', '',
        '本轮未发现这套“打乱＋同模型复核”带来稳定整体增益：相对同轮原顺序新协议，完整视觉仅增加 9 题（+0.33 个百分点，95% 区间跨零），固定 Gold-positive 掩码反而减少 69 题（−2.52 个百分点，95% 区间不跨零）。格式完整性明显改善，视觉与几何判断仍有错误，同模型复核也会改错。', '',
        '全部 2,739 题已完成。每个视觉条件包含 7,064 次排列输出和 2,739 次逐题复核；两个条件共 14,128 次排列输出、5,478 次复核，另有格式重试。完整视觉与固定原 Gold-positive 掩码分别运行。', '',
        '## 全量结果', '', '| 视觉条件 | 阶段 | 正确 / 2,739 | 准确率 | 弃答 | 已回答题准确率 |', '|---|---|---:|---:|---:|---:|']
    for c,name in NAMES.items():
        for stage,label in STAGES.items():
            v=s['cohorts']['all'][c]['stages'][stage]
            lines.append(f"| {name} | {label} | {v['correct']} | {v['accuracy']:.2%} | {v['abstained']} | {v['accuracy_when_answered']:.2%} |")
    lines += ['', '投票平票、无有效票均弃答；上表总体准确率把弃答计为未答对。复核优先使用有效的复核答案；复核无效时退回唯一投票胜者，仍无胜者则弃答。', '',
        '![阶段准确率](../results/balanced-options-full-20261116/stage_accuracy.png)', '',
        '## 打乱与复核分别带来什么', '',
        '以下比较均在本轮新协议内进行。95% 区间采用共享图片连通分组的 3,000 次 cluster bootstrap，避免把共享图片的题当作独立样本。', '',
        '| 视觉条件 | 阶段变化 | 准确率变化（百分点） | 95% 区间 |', '|---|---|---:|---|']
    for c,name in NAMES.items():
        st=s['cohorts']['all'][c]['stages']
        for before,after in [('identity','vote'),('identity','reviewed'),('vote','reviewed')]:
            ci=s['cluster_bootstrap_ci95_pp'][c][before+'_to_'+after]
            lines.append(f"| {name} | {STAGES[before]} → {STAGES[after]} | {100*(st[after]['accuracy']-st[before]['accuracy']):+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] |")
    lines += ['', '| 视觉条件 | 投票错/弃答 → 复核正确 | 投票正确 → 复核错误 | 改变一致有效投票的题数 |', '|---|---:|---:|---:|']
    for c,name in NAMES.items():
        v=s['cohorts']['all'][c];d=v['review_vs_vote']
        lines.append(f"| {name} | {d['gained']} | {d['lost']} | {v['review_changed_unanimous']} |")
    lines += ['', '复核结果已按预先固定的规则完整保留；不能因为看到标签后发现复核有害，就事后挑选投票或复核中更有利的答案。', '',
        '固定 Gold-positive 条件中，1,818 题具有一致有效投票，其中原本答对 1,596 题，复核后只剩 1,533 题答对。这个子集净损失 63 题，是复核整体退步的重要来源。对于人脸自身视角，复核能改善系统性的左右判断错误；对于场景 mental rotation，固定掩码原序 55/120 降至复核 37/120。复核效果具有明显题型差异。', '',
        '## 原 Gold-positive 601 道错题与关键题型', '',
        '| 子集 | 题数 | 视觉条件 | 原顺序正确 | 投票正确 | 复核正确 |', '|---|---:|---|---:|---:|---:|']
    for cohort,name in [('historical_positive_failures','历史 Gold-positive 错题'),('historical_positive_correct','历史 Gold-positive 正确题'),('previous_regressions','历史筛选后退步'),('face_own','人脸自身视角'),('mental','场景 mental rotation')]:
        for c,clabel in NAMES.items():
            v=s['cohorts'][cohort][c]
            lines.append(f"| {name} | {v['count']} | {clabel} | "+' | '.join(str(v['stages'][stage]['correct']) for stage in STAGES)+' |')
    lines += ['', '历史正确率来自旧提示与旧解析器，不能把历史到本轮的全部变化都归因于打乱。旧结果存在截断和首个字母误解析；本轮同时改变了解释要求、生成预算、答案解析和批量推理。', '',
        '对历史 601 道 Gold-positive 错题，本轮固定掩码复核答对 253 道；同时历史 2,138 道正确题中有 386 道变成错误，因此总数从历史 2,138 降到 2,005。这个对照用于解释得失，不能单独估计打乱的因果效果。', '',
        '## 输出合理性与完整性', '',
        '| 视觉条件 | 排列首轮无效、需重试 | 重试后仍无效 | 无效复核 | 最终排列解释超过 70 词 | 总生成 token |', '|---|---:|---:|---:|---:|---:|']
    for c,name in NAMES.items():
        q=s['quality'][c];d=diagnostics[c]
        # Error counters can overlap; unique invalid totals are calculated below.
        records=json.loads((OUT/'review_records.json').read_text())
        invalid=sum(not t['quality']['valid'] for r in records for t in r['conditions'][c]['trials'])
        invreview=sum(not r['conditions'][c]['review']['quality']['valid'] for r in records)
        lines.append(f"| {name} | {q['retries']} | {invalid} | {invreview} | {d['final_trial_over_70_words']} | {d['total_generated_tokens']:,} |")
    lines += ['', '每次排列输出要求简短可见证据和一个末尾 `<answer>X</answer>`；初始预算 256 token，无效输出重试一次，预算 768 token。检查截断、缺少或重复结论、答案越界、缺少解释、明确结论冲突、引用不存在的选项。解释长度要求不是硬截断规则，超长情况单独统计。逐题复核也使用最多 768 token，并查看原图、全部排列响应与映射，不读取标准答案。', '',
        '这些检查覆盖结构完整性和部分内部一致性。同一个模型的复核不能独立验证全部视觉事实，也可能产生“看似合理”的错误解释。', '',
        '抽查第 413 题：图片中人物向自身右侧转头，标准为 A。固定 Gold-positive 条件两次排列均映射为原 A，复核却改成 B，且把解释改为左转。完整视觉条件中，两次都输出显示字母 B，但一次说左、一次说右，映射后互相冲突。此例说明完整解释和多次重复均不能代替视觉判断。原图及所有响应可在浏览器查阅。', '',
        '第 2445 题则相反：完整视觉四次排列全部映射为错误候选 B，复核改成正确 A；固定 Gold-positive 的投票为 B/D 平票，复核也选对 A。因此不能预设“一致投票必然更可靠”，也不能预设“复核总会纠错”。', '',
        '第 2629 题的场景旋转输出这次均已完整，但完整视觉复核选 B、固定 Gold-positive 复核选 C，标准为 D。部分解释把“把手朝右下，顺时针旋转后朝右上”作为依据，显示错误还涉及旋转推理；消除截断并不自动消除任务错误。', '',
        '## 评测设计与可比性', '',
        '- 二、三、四选题分别运行 2、3、4 个不重复排列：原顺序加随机候选环的幂次，每个候选恰好处在每个字母位置一次。四选题未枚举全部 24 个排列。',
        '- 文本二选题仅交换选项含义，时间顺序图像保持不动；图片候选题重排候选图片、缓存特征及网格，参考图片固定。先将每次答案映射回原候选身份，再投票。',
        '- 固定原 Gold-positive 掩码来自原提示与正确答案的归因，随所属图片移动；没有在每个排列下重新计算 IG。这是冻结 oracle 掩码对照，不能称作无需答案的 token 选择器。',
        '- 完整视觉分支的提示、投票和选择不读取正确答案。标签仅用于事后评分；原 oracle 掩码本身已使用标签。',
        '- 模型为 Qwen3.5-9B，BF16、贪心解码。批量与单条推理的文本可能因数值差异不同；已保留对照。阶段变化也包含额外模型调用与上下文变化，不能解释成纯位置偏置的因果效应。',
        '- 原生处理器与缓存特征快速路径的 input IDs、视觉 token 类型、网格完全一致检查通过；最终审计核对数据与源码 SHA、全部排列、图像映射、输出质量、投票、标签盲选择和评分。', '',
        '## 每种题型', '', '| 题型 | N | 完整视觉原序 / 投票 / 复核 | 固定 Gold-positive 原序 / 投票 / 复核 |', '|---|---:|---|---|']
    for task,values in s['tasks'].items():
        a=values['full'];b=values['frozen_gold_positive']
        fmt=lambda v:' / '.join(f"{v['stages'][stage]['accuracy']:.1%}" for stage in STAGES)
        lines.append(f"| {task} | {a['count']} | {fmt(a)} | {fmt(b)} |")
    lines += ['', '## 产物与复现', '',
        '- [全部题目交互浏览器](../results/balanced-options-full-20261116/review_browser.html)：带原图缩略图，可筛选排列冲突、复核改错和无效输出。下载或本地打开 HTML 时保持旁边的 thumbnails 目录。',
        '- [逐题最终答案 CSV](../results/balanced-options-full-20261116/selected_answers.csv)、[完整统计](../results/balanced-options-full-20261116/summary.json)、[输出诊断](../results/balanced-options-full-20261116/output_diagnostics.json)、[最终审计](../results/balanced-options-full-20261116/audit.json)。',
        '- [运行配置与源码摘要](../results/balanced-options-full-20261116/manifest.json)；rows 中保留每次生成的原文、token IDs、重试、映射及复核，sources 中保存运行源码快照。', '',
        '```bash',
        '/home/jingyue/icml2027/.venv-vsibench/bin/python -m scripts.analyze_balanced_option_evaluation --final',
        'python3 -m scripts.export_balanced_option_review',
        'python3 -m scripts.report_balanced_option_evaluation',
        '```', '']
    target=ROOT/'docs/balanced-option-evaluation-20261116.md';target.write_text('\n'.join(lines));print(target)
    provenance={}
    for name in ['scripts/analyze_balanced_option_evaluation.py','scripts/export_balanced_option_review.py','scripts/report_balanced_option_evaluation.py']:
        source=ROOT/name;dest=OUT/'sources'/name;dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(source.read_bytes())
        provenance[name]=hashlib.sha256(source.read_bytes()).hexdigest()
    (OUT/'analysis_sources.json').write_text(json.dumps(provenance,indent=2)+'\n')


if __name__ == '__main__':
    main()

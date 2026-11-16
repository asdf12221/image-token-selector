# 多次打乱选项、完整输出与逐题复核（2026-11-16）

本轮未发现这套“打乱＋同模型复核”带来稳定整体增益：相对同轮原顺序新协议，完整视觉仅增加 9 题（+0.33 个百分点，95% 区间跨零），固定 Gold-positive 掩码反而减少 69 题（−2.52 个百分点，95% 区间不跨零）。格式完整性明显改善，视觉与几何判断仍有错误，同模型复核也会改错。

全部 2,739 题已完成。每个视觉条件包含 7,064 次排列输出和 2,739 次逐题复核；两个条件共 14,128 次排列输出、5,478 次复核，另有格式重试。完整视觉与固定原 Gold-positive 掩码分别运行。

## 全量结果

| 视觉条件 | 阶段 | 正确 / 2,739 | 准确率 | 弃答 | 已回答题准确率 |
|---|---|---:|---:|---:|---:|
| 完整视觉 | 原顺序＋新解释协议 | 1893 | 69.11% | 2 | 69.16% |
| 完整视觉 | 多顺序映射投票 | 1736 | 63.38% | 451 | 75.87% |
| 完整视觉 | 逐题证据复核后 | 1902 | 69.44% | 1 | 69.47% |
| 固定原 Gold-positive 掩码 | 原顺序＋新解释协议 | 2074 | 75.72% | 1 | 75.75% |
| 固定原 Gold-positive 掩码 | 多顺序映射投票 | 1869 | 68.24% | 449 | 81.62% |
| 固定原 Gold-positive 掩码 | 逐题证据复核后 | 2005 | 73.20% | 0 | 73.20% |

投票平票、无有效票均弃答；上表总体准确率把弃答计为未答对。复核优先使用有效的复核答案；复核无效时退回唯一投票胜者，仍无胜者则弃答。

![阶段准确率](../results/balanced-options-full-20261116/stage_accuracy.png)

## 打乱与复核分别带来什么

以下比较均在本轮新协议内进行。95% 区间采用共享图片连通分组的 3,000 次 cluster bootstrap，避免把共享图片的题当作独立样本。

| 视觉条件 | 阶段变化 | 准确率变化（百分点） | 95% 区间 |
|---|---|---:|---|
| 完整视觉 | 原顺序＋新解释协议 → 多顺序映射投票 | -5.73 | [-7.42, -4.07] |
| 完整视觉 | 原顺序＋新解释协议 → 逐题证据复核后 | +0.33 | [-1.59, +2.19] |
| 完整视觉 | 多顺序映射投票 → 逐题证据复核后 | +6.06 | [+3.27, +9.13] |
| 固定原 Gold-positive 掩码 | 原顺序＋新解释协议 → 多顺序映射投票 | -7.48 | [-9.18, -5.73] |
| 固定原 Gold-positive 掩码 | 原顺序＋新解释协议 → 逐题证据复核后 | -2.52 | [-3.98, -0.84] |
| 固定原 Gold-positive 掩码 | 多顺序映射投票 → 逐题证据复核后 | +4.97 | [+2.87, +7.01] |

| 视觉条件 | 投票错/弃答 → 复核正确 | 投票正确 → 复核错误 | 改变一致有效投票的题数 |
|---|---:|---:|---:|
| 完整视觉 | 371 | 205 | 180 |
| 固定原 Gold-positive 掩码 | 342 | 206 | 167 |

复核结果已按预先固定的规则完整保留；不能因为看到标签后发现复核有害，就事后挑选投票或复核中更有利的答案。

固定 Gold-positive 条件中，1,818 题具有一致有效投票，其中原本答对 1,596 题，复核后只剩 1,533 题答对。这个子集净损失 63 题，是复核整体退步的重要来源。对于人脸自身视角，复核能改善系统性的左右判断错误；对于场景 mental rotation，固定掩码原序 55/120 降至复核 37/120。复核效果具有明显题型差异。

## 原 Gold-positive 601 道错题与关键题型

| 子集 | 题数 | 视觉条件 | 原顺序正确 | 投票正确 | 复核正确 |
|---|---:|---|---:|---:|---:|
| 历史 Gold-positive 错题 | 601 | 完整视觉 | 199 | 211 | 242 |
| 历史 Gold-positive 错题 | 601 | 固定原 Gold-positive 掩码 | 233 | 207 | 253 |
| 历史 Gold-positive 正确题 | 2138 | 完整视觉 | 1694 | 1525 | 1660 |
| 历史 Gold-positive 正确题 | 2138 | 固定原 Gold-positive 掩码 | 1841 | 1662 | 1752 |
| 历史筛选后退步 | 45 | 完整视觉 | 30 | 27 | 30 |
| 历史筛选后退步 | 45 | 固定原 Gold-positive 掩码 | 25 | 20 | 22 |
| 人脸自身视角 | 94 | 完整视觉 | 26 | 12 | 60 |
| 人脸自身视角 | 94 | 固定原 Gold-positive 掩码 | 34 | 13 | 44 |
| 场景 mental rotation | 120 | 完整视觉 | 48 | 48 | 42 |
| 场景 mental rotation | 120 | 固定原 Gold-positive 掩码 | 55 | 35 | 37 |

历史正确率来自旧提示与旧解析器，不能把历史到本轮的全部变化都归因于打乱。旧结果存在截断和首个字母误解析；本轮同时改变了解释要求、生成预算、答案解析和批量推理。

对历史 601 道 Gold-positive 错题，本轮固定掩码复核答对 253 道；同时历史 2,138 道正确题中有 386 道变成错误，因此总数从历史 2,138 降到 2,005。这个对照用于解释得失，不能单独估计打乱的因果效果。

## 输出合理性与完整性

| 视觉条件 | 排列首轮无效、需重试 | 重试后仍无效 | 无效复核 | 最终排列解释超过 70 词 | 总生成 token |
|---|---:|---:|---:|---:|---:|
| 完整视觉 | 26 | 3 | 2 | 260 | 620,510 |
| 固定原 Gold-positive 掩码 | 48 | 6 | 0 | 376 | 649,813 |

每次排列输出要求简短可见证据和一个末尾 `<answer>X</answer>`；初始预算 256 token，无效输出重试一次，预算 768 token。检查截断、缺少或重复结论、答案越界、缺少解释、明确结论冲突、引用不存在的选项。解释长度要求不是硬截断规则，超长情况单独统计。逐题复核也使用最多 768 token，并查看原图、全部排列响应与映射，不读取标准答案。

这些检查覆盖结构完整性和部分内部一致性。同一个模型的复核不能独立验证全部视觉事实，也可能产生“看似合理”的错误解释。

抽查第 413 题：图片中人物向自身右侧转头，标准为 A。固定 Gold-positive 条件两次排列均映射为原 A，复核却改成 B，且把解释改为左转。完整视觉条件中，两次都输出显示字母 B，但一次说左、一次说右，映射后互相冲突。此例说明完整解释和多次重复均不能代替视觉判断。原图及所有响应可在浏览器查阅。

第 2445 题则相反：完整视觉四次排列全部映射为错误候选 B，复核改成正确 A；固定 Gold-positive 的投票为 B/D 平票，复核也选对 A。因此不能预设“一致投票必然更可靠”，也不能预设“复核总会纠错”。

第 2629 题的场景旋转输出这次均已完整，但完整视觉复核选 B、固定 Gold-positive 复核选 C，标准为 D。部分解释把“把手朝右下，顺时针旋转后朝右上”作为依据，显示错误还涉及旋转推理；消除截断并不自动消除任务错误。

## 评测设计与可比性

- 二、三、四选题分别运行 2、3、4 个不重复排列：原顺序加随机候选环的幂次，每个候选恰好处在每个字母位置一次。四选题未枚举全部 24 个排列。
- 文本二选题仅交换选项含义，时间顺序图像保持不动；图片候选题重排候选图片、缓存特征及网格，参考图片固定。先将每次答案映射回原候选身份，再投票。
- 固定原 Gold-positive 掩码来自原提示与正确答案的归因，随所属图片移动；没有在每个排列下重新计算 IG。这是冻结 oracle 掩码对照，不能称作无需答案的 token 选择器。
- 完整视觉分支的提示、投票和选择不读取正确答案。标签仅用于事后评分；原 oracle 掩码本身已使用标签。
- 模型为 Qwen3.5-9B，BF16、贪心解码。批量与单条推理的文本可能因数值差异不同；已保留对照。阶段变化也包含额外模型调用与上下文变化，不能解释成纯位置偏置的因果效应。
- 原生处理器与缓存特征快速路径的 input IDs、视觉 token 类型、网格完全一致检查通过；最终审计核对数据与源码 SHA、全部排列、图像映射、输出质量、投票、标签盲选择和评分。

## 每种题型

| 题型 | N | 完整视觉原序 / 投票 / 复核 | 固定 Gold-positive 原序 / 投票 / 复核 |
|---|---:|---|---|
| car_canonical_view_selection_back | 19 | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% |
| car_canonical_view_selection_left | 19 | 31.6% / 21.1% / 26.3% | 89.5% / 89.5% / 100.0% |
| car_canonical_view_selection_right | 20 | 35.0% / 55.0% / 60.0% | 85.0% / 85.0% / 80.0% |
| car_identity | 80 | 98.8% / 98.8% / 80.0% | 100.0% / 100.0% / 83.8% |
| car_identity_quartet_imagefirst | 9 | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 88.9% |
| car_identity_quartet_interleaved | 5 | 100.0% / 100.0% / 80.0% | 100.0% / 100.0% / 100.0% |
| car_identity_quartet_textfirst | 6 | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% |
| car_mental_rotation | 20 | 60.0% / 40.0% / 65.0% | 95.0% / 65.0% / 85.0% |
| car_rotation_classification | 80 | 55.0% / 43.8% / 57.5% | 52.5% / 42.5% / 51.2% |
| face_canonical_view_selection_own_perspective_left | 23 | 52.2% / 30.4% / 69.6% | 87.0% / 65.2% / 78.3% |
| face_canonical_view_selection_own_perspective_right | 19 | 57.9% / 31.6% / 63.2% | 84.2% / 73.7% / 78.9% |
| face_canonical_view_selection_viewer_perspective_left | 17 | 47.1% / 5.9% / 58.8% | 82.4% / 41.2% / 82.4% |
| face_canonical_view_selection_viewer_perspective_right | 18 | 27.8% / 5.6% / 22.2% | 61.1% / 16.7% / 61.1% |
| face_identity | 79 | 96.2% / 100.0% / 86.1% | 100.0% / 100.0% / 84.8% |
| face_identity_quartet_imagefirst | 7 | 100.0% / 100.0% / 71.4% | 100.0% / 100.0% / 100.0% |
| face_identity_quartet_interleaved | 8 | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% |
| face_identity_quartet_textfirst | 4 | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% |
| face_rotation_classification_own_perspective | 94 | 27.7% / 12.8% / 63.8% | 36.2% / 13.8% / 46.8% |
| face_rotation_classification_viewer_perspective | 70 | 61.4% / 41.4% / 72.9% | 74.3% / 51.4% / 81.4% |
| infinigen_mental_rotation | 120 | 40.0% / 40.0% / 35.0% | 45.8% / 29.2% / 30.8% |
| infinigen_rotation_selection_back_full_occlusion | 9 | 33.3% / 33.3% / 33.3% | 33.3% / 0.0% / 44.4% |
| infinigen_rotation_selection_back_no_occlusion | 49 | 32.7% / 20.4% / 26.5% | 36.7% / 20.4% / 42.9% |
| infinigen_rotation_selection_back_partial_occlusion | 47 | 46.8% / 6.4% / 38.3% | 55.3% / 19.1% / 48.9% |
| infinigen_rotation_selection_left_full_occlusion | 5 | 60.0% / 40.0% / 40.0% | 40.0% / 20.0% / 40.0% |
| infinigen_rotation_selection_left_no_occlusion | 62 | 33.9% / 33.9% / 32.3% | 43.5% / 37.1% / 45.2% |
| infinigen_rotation_selection_left_partial_occlusion | 43 | 23.3% / 20.9% / 27.9% | 46.5% / 44.2% / 34.9% |
| infinigen_rotation_selection_right_full_occlusion | 7 | 28.6% / 28.6% / 28.6% | 14.3% / 28.6% / 0.0% |
| infinigen_rotation_selection_right_no_occlusion | 61 | 27.9% / 23.0% / 27.9% | 36.1% / 41.0% / 39.3% |
| infinigen_rotation_selection_right_partial_occlusion | 40 | 17.5% / 27.5% / 30.0% | 30.0% / 32.5% / 37.5% |
| infinigen_spatial_relation_grounding_far_near | 152 | 95.4% / 90.1% / 92.1% | 99.3% / 96.7% / 95.4% |
| infinigen_spatial_relation_grounding_left_right | 286 | 93.7% / 91.6% / 94.8% | 95.8% / 94.1% / 95.8% |
| infinigen_spatial_relation_transformation_w_premise_back | 33 | 97.0% / 93.9% / 97.0% | 100.0% / 97.0% / 93.9% |
| infinigen_spatial_relation_transformation_w_premise_left | 58 | 63.8% / 53.4% / 70.7% | 58.6% / 53.4% / 58.6% |
| infinigen_spatial_relation_transformation_w_premise_right | 53 | 79.2% / 69.8% / 69.8% | 71.7% / 62.3% / 69.8% |
| infinigen_spatial_relation_transformation_wo_premise_back | 36 | 50.0% / 41.7% / 63.9% | 55.6% / 41.7% / 72.2% |
| infinigen_spatial_relation_transformation_wo_premise_left | 58 | 58.6% / 51.7% / 65.5% | 60.3% / 50.0% / 56.9% |
| infinigen_spatial_relation_transformation_wo_premise_right | 52 | 69.2% / 55.8% / 69.2% | 78.8% / 59.6% / 75.0% |
| infinigen_spatial_relationship_dynamic_front_back | 78 | 80.8% / 56.4% / 75.6% | 79.5% / 66.7% / 78.2% |
| infinigen_spatial_relationship_dynamic_left_right | 78 | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% |
| infinigen_spatial_relationship_front_behind | 198 | 96.0% / 95.5% / 92.4% | 97.5% / 96.0% / 94.4% |
| object_canonical_view_selection_back | 80 | 78.8% / 82.5% / 72.5% | 91.2% / 90.0% / 90.0% |
| object_canonical_view_selection_left | 86 | 57.0% / 54.7% / 57.0% | 74.4% / 73.3% / 69.8% |
| object_canonical_view_selection_right | 57 | 49.1% / 50.9% / 49.1% | 57.9% / 66.7% / 50.9% |
| object_identity_imagefirst | 33 | 93.9% / 97.0% / 90.9% | 87.9% / 97.0% / 90.9% |
| object_identity_interleaved | 35 | 88.6% / 91.4% / 80.0% | 91.4% / 94.3% / 77.1% |
| object_identity_quartet_imagefirst | 42 | 90.5% / 95.2% / 78.6% | 95.2% / 97.6% / 81.0% |
| object_identity_quartet_interleaved | 38 | 89.5% / 92.1% / 94.7% | 94.7% / 94.7% / 97.4% |
| object_identity_quartet_textfirst | 22 | 95.5% / 95.5% / 100.0% | 90.9% / 95.5% / 90.9% |
| object_identity_textfirst | 37 | 91.9% / 97.3% / 89.2% | 97.3% / 100.0% / 94.6% |
| object_mental_rotation | 78 | 39.7% / 43.6% / 41.0% | 57.7% / 47.4% / 52.6% |
| object_rotation_classification_imagefirst | 35 | 48.6% / 22.9% / 54.3% | 57.1% / 14.3% / 62.9% |
| object_rotation_classification_interleaved | 47 | 46.8% / 23.4% / 51.1% | 53.2% / 29.8% / 51.1% |
| object_rotation_classification_textfirst | 27 | 55.6% / 33.3% / 55.6% | 63.0% / 37.0% / 63.0% |

## 产物与复现

- [全部题目交互浏览器](../results/balanced-options-full-20261116/review_browser.html)：带原图缩略图，可筛选排列冲突、复核改错和无效输出。下载或本地打开 HTML 时保持旁边的 thumbnails 目录。
- [逐题最终答案 CSV](../results/balanced-options-full-20261116/selected_answers.csv)、[完整统计](../results/balanced-options-full-20261116/summary.json)、[输出诊断](../results/balanced-options-full-20261116/output_diagnostics.json)、[最终审计](../results/balanced-options-full-20261116/audit.json)。
- [运行配置与源码摘要](../results/balanced-options-full-20261116/manifest.json)；rows 中保留每次生成的原文、token IDs、重试、映射及复核，sources 中保存运行源码快照。

```bash
/home/jingyue/icml2027/.venv-vsibench/bin/python -m scripts.analyze_balanced_option_evaluation --final
python3 -m scripts.export_balanced_option_review
python3 -m scripts.report_balanced_option_evaluation
```

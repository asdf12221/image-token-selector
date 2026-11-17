# Image token 打乱：跨空间与视觉任务实验（2026-11-16 启动）

完成 11 个 benchmark、112 个任务分层的筛查：3,538 题；随后在 8 个有独立留出数据的任务分层上复测 642 题。每题为原始顺序加三个独立打乱种子，共 16,720 条主实验输出。全程最多使用 GPU 0–3 四张卡。

在本次独立复测中，点估计损失最大的是 **cv_bench / Count**：原始 68.75% → 打乱均值 46.88%，下降 **21.88 个百分点**。任务间置信区间重叠时，不支持宣称其显著超过所有其他任务。以下排名限于实际覆盖的任务、模型和干预位置。

## 独立图片 / 已知场景复测

任务分层由筛查结果选择；题目按事先固定的随机顺序选取，不依据个别题的正确性筛选。所有复测图片的解码像素哈希，以及可获得的场景标识，均与同一 benchmark 的全部筛查题隔离。筛查和复测结果分别报告，避免把发现阶段的最高点估计当作无偏估计。

| Benchmark / 任务 | N | 场景簇 | 原始准确率 | 打乱均值 | 损失（百分点） | 95% CI | 三种子损失 |
|---|---:|---:|---:|---:|---:|---|---|
| cv_bench / Count | 96 | 96 | 68.75% | 46.88% | **+21.88** | [+13.19, +30.22] | +23.96, +25.00, +16.67 |
| blink / Visual Correspondence | 96 | 95 | 84.38% | 72.22% | **+12.15** | [+4.56, +19.80] | +12.50, +12.50, +11.46 |
| blink / Semantic Correspondence | 96 | 96 | 48.96% | 39.58% | **+9.38** | [+0.00, +19.44] | +7.29, +9.38, +11.46 |
| multihopspatial / 1hop / exo | 96 | 96 | 80.21% | 71.18% | **+9.03** | [+1.74, +16.67] | +6.25, +12.50, +8.33 |
| 3dsrbench / location_next_to | 96 | 87 | 82.29% | 73.61% | **+8.68** | [+1.09, +16.32] | +6.25, +6.25, +13.54 |
| ssi_bench / ground_height | 68 | 68 | 10.29% | 6.86% | **+3.43** | [-2.45, +9.80] | +2.94, +2.94, +4.41 |
| mmsi_bench / Positional Relationship (Cam.–Cam.) | 55 | 51 | 36.36% | 33.94% | **+2.42** | [-9.77, +14.47] | +10.91, +0.00, -3.64 |
| spinbench / infinigen_spatial_transformation_with_premise | 39 | 36 | 71.79% | 72.65% | **-0.85** | [-11.11, +10.53] | -2.56, +0.00, +0.00 |

损失 = 原始准确率 − 三种子平均准确率。95% 区间是按共享图片 / 已知场景连通分量配对 bootstrap（2,000 次），条件于这三个固定种子；不包含新种子的全部不确定性，也不是 112 类任务的同时置信区间。三种子列帮助区分种子波动。

## 筛查中损失最大的 20 个任务

多数分层最多 32 题；筛查排名有小样本和多重比较带来的偏高风险，主要用于选择复测任务。

| Benchmark / 任务 | N | 场景簇 | 原始准确率 | 打乱均值 | 损失（百分点） | 95% CI | 三种子损失 |
|---|---:|---:|---:|---:|---:|---|---|
| cv_bench / Count | 32 | 32 | 84.38% | 47.92% | **+36.46** | [+22.92, +52.08] | +40.62, +37.50, +31.25 |
| 3dsrbench / location_next_to | 32 | 32 | 81.25% | 59.38% | **+21.88** | [+6.25, +37.50] | +25.00, +18.75, +21.88 |
| blink / Visual Correspondence | 32 | 32 | 87.50% | 68.75% | **+18.75** | [+5.18, +32.29] | +25.00, +15.62, +15.62 |
| mmsi_bench / Positional Relationship (Cam.–Cam.) | 32 | 28 | 50.00% | 33.33% | **+16.67** | [+3.12, +30.30] | +12.50, +18.75, +18.75 |
| spinbench / infinigen_spatial_transformation_with_premise | 32 | 29 | 71.88% | 56.25% | **+15.62** | [+6.45, +25.56] | +15.62, +9.38, +21.88 |
| blink / Semantic Correspondence | 32 | 32 | 50.00% | 36.46% | **+13.54** | [-6.25, +32.29] | +15.62, +15.62, +9.38 |
| ssi_bench / ground_height | 32 | 32 | 15.62% | 2.08% | **+13.54** | [+1.04, +28.12] | +15.62, +12.50, +12.50 |
| multihopspatial / 1hop / exo | 32 | 32 | 71.88% | 60.42% | **+11.46** | [-1.04, +23.96] | +9.38, +9.38, +15.62 |
| spinbench / car_canonical_view_selection | 32 | 1 | 71.88% | 61.46% | **+10.42** | 单簇，无法估计 | +12.50, +6.25, +12.50 |
| 3dsrbench / orientation_in_front_of | 32 | 31 | 68.75% | 58.33% | **+10.42** | [-2.15, +23.66] | +12.50, +9.38, +9.38 |
| blink / Art Style | 32 | 32 | 78.12% | 68.75% | **+9.38** | [+0.00, +19.82] | +9.38, +9.38, +9.38 |
| spinbench / car_rotation_classification | 32 | 1 | 59.38% | 50.00% | **+9.38** | 单簇，无法估计 | +12.50, +6.25, +9.38 |
| spinbench / infinigen_spatial_relationship_front_behind | 32 | 25 | 96.88% | 87.50% | **+9.38** | [+0.98, +20.43] | +9.38, +12.50, +6.25 |
| multihopspatial / 3hop / ego | 32 | 32 | 28.12% | 18.75% | **+9.38** | [-4.17, +22.92] | +15.62, +6.25, +6.25 |
| blink / Counting | 32 | 32 | 71.88% | 63.54% | **+8.33** | [-1.04, +19.79] | +6.25, +12.50, +6.25 |
| spinbench / face_canonical_view_selection_own_perspective | 32 | 31 | 65.62% | 57.29% | **+8.33** | [-7.53, +24.73] | +12.50, +6.25, +6.25 |
| spinbench / object_identity | 32 | 32 | 96.88% | 88.54% | **+8.33** | [+2.08, +16.67] | +9.38, +6.25, +9.38 |
| spacecast / L3 / Rotate Camera Direction | 32 | 27 | 18.75% | 10.42% | **+8.33** | [-4.17, +21.30] | +9.38, +6.25, +9.38 |
| 3dsrbench / multi_object_viewpoint_towards_object | 32 | 29 | 37.50% | 29.17% | **+8.33** | [-3.45, +20.00] | +9.38, +6.25, +9.38 |
| spinbench / infinigen_rotation_selection_full_occlusion | 21 | 21 | 38.10% | 30.16% | **+7.94** | [-1.59, +19.05] | +4.76, +9.52, +9.52 |

## 实际覆盖

| Benchmark | 分层数 | 筛查题数 | 内容 |
|---|---:|---:|---|
| cv_bench | 4 | 128 | 计数、二维关系、深度、距离 |
| blink | 14 | 448 | 14 类视觉任务：跨图对应、计数、拼图、定位、风格、相似性、深度、反射率、空间关系、IQ 等 |
| embspatial | 6 | 192 | 室内场景的上、下、左、右、近、远 |
| mmsi_bench | 11 | 352 | 属性、测量、多视角推理、相机 / 物体运动、物体 / 相机 / 区域位置关系 |
| spinbench | 24 | 745 | 身份、标准视角、旋转分类、心理旋转、遮挡、静态 / 动态关系、空间变换 |
| mindcube_tinybench | 8 | 233 | 线性 / 正交、多观察者和物体参照、同时 / 顺序 / 旋转 |
| ssi_bench | 10 | 320 | 高度、角度、尺度、距离、面积、体积、多视图几何、图跳数、环长、多视图拓扑 |
| spacecast | 16 | 512 | L1 感知、L2 移动 / 旋转 / 删除、L3 坐标旋转；方向、距离、遮挡、依附 |
| multihopspatial | 6 | 192 | 1 / 2 / 3 跳 × ego / exo；选择与定位 |
| 3dsrbench | 12 | 384 | 高度、位置、朝向、多物体距离 / 朝向 / 平行 / 视点 |
| mmvp | 1 | 32 | 细粒度视觉区分，成对抽样并另计整对准确率 |

## 干预和生成协议

模型是本地 Qwen3.5-9B，BF16、SDPA、greedy、关闭 thinking，每张图最多 1,048,576 像素。视觉编码器及 merger 正常处理原图，随后在**每张图内部**打乱完整特征向量，重新填入原有的 LLM 图像位置。图片之间不交换 token；文本、图片顺序、位置 ID、特征值和 token 数量均保持实验协议规定的原样。

三个随机种子为 20261117 / 20261118 / 20261119，置换由 benchmark、原始行号、图号和种子共同确定，不依赖 GPU 或调度顺序。原始与打乱条件共享原图生成的同一批视觉特征。每个置换均用逆置换检查，逐元素精确恢复原特征。各 worker 在每个 benchmark 的首题额外运行原图直接推理，验证其生成 token 与缓存原始特征条件完全一致。

起始生成预算 512 token；仅在用尽预算时从头重跑至 2,048 token。保留两次尝试，不丢弃难题、答错题或截断题。使用本地参考提示词和评分实现；SpinBench 额外要求 `<answer>X</answer>` 最终标签，以避免先前发现的正文字母误解析。

SSI exact accuracy 与 pairwise accuracy 分开，Multihop MCQ 与 Acc@50IoU 分开，MMVP 单题与整对准确率分开。3DSR 每个 qid 只取首个规范题，报告逐题准确率，**不是 circular 官方总分**。本实验分层抽样，不将汇总值冒充官方全量 benchmark 分数。外部 judge 任务、视频任务及尚未安装评分协议的任务未纳入。

## 完整性与答案解析审计

| 阶段 | 主输出 | 原图 / 缓存一致性检查 | 重试输出数 | 最终截断输出数 | 空输出数 | 最终选项与原评分正确性分歧 |
|---|---:|---:|---:|---:|---:|---:|
| screen | 14152 | 44 | 242 | 64 | 0 | 70 |
| confirm | 2568 | 28 | 41 | 9 | 0 | 18 |

审计在 CPU 上重新加载原始数据，逐条重算原评分和归一化指标，重建提示词、重算解码图片哈希，检查 token 解码、EOS / 截断、配对覆盖、置换种子与哈希。全部检查通过。疑似输出异常保留在各阶段 audit JSON 中，不静默过滤。

另提供保守的最终选项敏感性分析：若末尾有明确选择，单独给参考评分器该字母；否则保留原评分。该分析不读取 gold 来选字母，不替换原结果，不冒充官方评分。它用于揭示长答案中正文选项被误抓的问题。

| 复测任务 | 原评分损失 / pp | 最终选项敏感性损失 / pp |
|---|---:|---:|
| cv_bench / Count | +21.88 | +21.88 |
| blink / Visual Correspondence | +12.15 | +12.15 |
| blink / Semantic Correspondence | +9.38 | +9.38 |
| multihopspatial / 1hop / exo | +9.03 | +9.03 |
| 3dsrbench / location_next_to | +8.68 | +8.68 |
| ssi_bench / ground_height | +3.43 | +3.43 |
| mmsi_bench / Positional Relationship (Cam.–Cam.) | +2.42 | +2.42 |
| spinbench / infinigen_spatial_transformation_with_premise | -0.85 | -0.85 |

截断敏感性保留所有题：将最终仍用尽预算的输出视为未知正确性，允许其在完整生成后任意变为正确或错误。下表给出损失的保守范围；它不是置信区间。

| 复测任务 | 有截断的题数 | 截断正确性任意变化时的损失范围 / pp |
|---|---:|---|
| cv_bench / Count | 0 | [+21.88, +21.88] |
| blink / Visual Correspondence | 0 | [+12.15, +12.15] |
| blink / Semantic Correspondence | 0 | [+9.38, +9.38] |
| multihopspatial / 1hop / exo | 4 | [+7.64, +11.11] |
| 3dsrbench / location_next_to | 0 | [+8.68, +8.68] |
| ssi_bench / ground_height | 0 | [+3.43, +3.43] |
| mmsi_bench / Positional Relationship (Cam.–Cam.) | 3 | [+1.21, +4.24] |
| spinbench / infinigen_spatial_transformation_with_premise | 0 | [-0.85, -0.85] |

## 如何解释

设图像特征矩阵为 X，行置换矩阵为 P，干预后为 PX。PᵀP = I，因此特征向量集合、均值、XᵀX、奇异值和任意对 token 对称的聚合在数学上保持不变。实验测量的是模型利用这些特征的**序列排列与原位置对应**时受到的影响，而非直接删除视觉内容。

如果一个任务显著退步，可认为当前模型对该任务的有序 token 组织存在依赖。计数可能依赖局部聚合与重复目标分离，跨图点对应可能依赖位置和局部结构，但这些是机制假设；本实验单独不能区分位置错配、局部邻接破坏、线性注意力 / 卷积的顺序依赖等因素。

视觉编码器已经把位置及上下文信息写入特征，后期打乱保留了这些信息。因此，小损失不能证明“任务不需要空间信息”。原始准确率接近猜测或很低的任务还存在地板效应，不能据其下降小就称为鲁棒。N 很小或只有少数场景簇的结果需要更多独立场景。

## 数据与复现入口

- [筛查全部任务表](../results/cross-task-image-shuffle-20261116/screen_ranking.md)、[可排序 HTML](../results/cross-task-image-shuffle-20261116/screen_ranking.html)、[CSV](../results/cross-task-image-shuffle-20261116/screen_ranking.csv)。
- [独立复测表](../results/cross-task-image-shuffle-20261116/confirm_ranking.md)、[可排序 HTML](../results/cross-task-image-shuffle-20261116/confirm_ranking.html)、[CSV](../results/cross-task-image-shuffle-20261116/confirm_ranking.csv)。
- [复测任务选择和跳过原因](../results/cross-task-image-shuffle-20261116/confirmation_selection.json)、[固定协议及源码摘要](../results/cross-task-image-shuffle-20261116/manifest.json)。
- [筛查审计](../results/cross-task-image-shuffle-20261116/screen_audit.json)、[复测审计](../results/cross-task-image-shuffle-20261116/confirm_audit.json)、[最终选项敏感性](../results/cross-task-image-shuffle-20261116/confirm_terminal_sensitivity.json)。
- 全部逐题四条件原始输出、生成 token、置换检查：`results/cross-task-image-shuffle-20261116/rows/<benchmark>/<row>.json`。

![独立复测任务损失](../results/cross-task-image-shuffle-20261116/confirm_top_losses.png)

```bash
PY=/home/jingyue/icml2027/.venv-vsibench/bin/python
OUT=results/cross-task-image-shuffle-20261116
$PY scripts/run_cross_task_image_shuffle.py setup --output "$OUT"
$PY scripts/launch_cross_task_image_shuffle.py --output "$OUT" --gpus 0,1,2,3 --phase screen
$PY scripts/report_cross_task_image_shuffle.py --output "$OUT" --phase screen --require-complete --plot
$PY scripts/prepare_image_shuffle_confirmation.py --output "$OUT"
$PY scripts/launch_cross_task_image_shuffle.py --output "$OUT" --gpus 0,1,2,3 --phase confirm
$PY scripts/report_cross_task_image_shuffle.py --output "$OUT" --phase confirm --require-complete --plot
$PY scripts/audit_cross_task_image_shuffle.py --output "$OUT" --phase screen --require-complete
$PY scripts/audit_cross_task_image_shuffle.py --output "$OUT" --phase confirm --require-complete
$PY scripts/finalize_cross_task_image_shuffle.py --output "$OUT"
```

复现新实验应使用新的输出目录；不要覆盖已有筛查、复测计划和逐题文件。

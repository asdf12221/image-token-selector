# VSI-Bench 原作者协议、Cambrian 与 EASI 对照

核对日期：2026-10-24。仅核查公开代码和现有运行记录，未启动新评测。

## 结论的范围

现有证据不能证明 Cambrian-S-7B 的较高分数是评分更宽松造成的。本地两模型使用相同题目、任务提示词、答案解析、指标、输出预算和源视频选帧；原生图像处理器、视觉 token 数和模型聊天模板仍不同。结果表示所记录配置下的表现，不代表相同计算量下的比较，也不代表分别复现所有外部榜单设置。

## 原作者的评测流程

来源为 vision-x-nyu/thinking-in-space 的 README、任务 YAML、utils.py 和启动脚本（main，读取于核对日期）：

- `https://raw.githubusercontent.com/vision-x-nyu/thinking-in-space/main/README.md`
- `https://raw.githubusercontent.com/vision-x-nyu/thinking-in-space/main/lmms_eval/tasks/vsibench/vsibench.yaml`
- `https://raw.githubusercontent.com/vision-x-nyu/thinking-in-space/main/lmms_eval/tasks/vsibench/utils.py`
- `https://raw.githubusercontent.com/vision-x-nyu/thinking-in-space/main/evaluate_all_in_one.sh`
- 原论文：`https://arxiv.org/html/2412.14171v1`

1. 使用 nyu-visionx/VSI-Bench 的 test split，零样本评测。当前本地完整集合为 5,130 道题。
2. 任务提示词介绍视频帧，附问题；选择题附选项并要求直接回答字母，数值题要求单词或短语。模型再使用其原生聊天模板。
3. 发布的任务 YAML 设置 max_new_tokens=16、temperature=0、do_sample=false、top_p=1、num_beams=1。
4. 发布代码取回答按空格切分后的第一段，移除末尾句点并 strip；选择题忽略大小写精确匹配，数值题转 float，失败计零。此流程不依赖外部 LLM 裁判。
5. 四类选择题使用 Accuracy，四类数值题使用 MRA。MRA 根据相对误差在多个容差阈值下是否合格取平均；论文将置信阈值写为 0.50、0.55、……、0.95。复现应以所固定版本的实际代码为准，包括边界比较。
6. 相对方向先平均 easy/medium/hard 三种难度；随后对八个任务分数等权平均。overall 不是全部题目的简单正确率。
7. 原作者没有在任务 YAML 中规定所有模型都必须使用同样帧数或分辨率。启动脚本默认 num_frames=32，多个模型引用该值；InternVL2 配置为 8 帧，GPT-4o 为最多 16 帧。选帧及图像处理由各模型适配器完成。不能把“32 帧”或“128 帧”单独称为唯一的官方标准。
8. 作者 README 提醒后续数据精修可能导致公开代码结果与原论文表格略有差异，复现需要固定数据版本。

## 本地评分实现与原作者代码的核对

将上述原作者 utils.py 与 evaluation/reference/vsi_helpers.py 比较：vsibench_doc_to_text、fuzzy_matching、exact_match、abs_dist_norm、mean_relative_accuracy、to_float、vsibench_process_results 的 Python AST 均一致。

聚合函数代码并非逐字一致：原作者额外输出百分数和表格字符串，本地返回 0–1 分数；相对方向缺失时的保护条件也不同。对于本次八类任务均完整覆盖的结果，两者的任务均分、方向三难度平均和八类等权平均公式一致。没有执行新的推理或重评分。

本地完整性记录：results/official-aligned-20261024/vsi_completion_validation.json。Cambrian-S-7B 为 67.5543%，Qwen3.5-9B 为 61.2732%，各完成 5,130 道题。

## Cambrian 的论文设置与发布适配器需要分开描述

Cambrian-S 原论文：`https://arxiv.org/html/2511.04670v1`，主文视频评测明确写为均匀采样 128 帧，附录 E.1 区分各训练阶段的 32/64/128 帧设置。

本地采用其发布适配器 process_video_with_decord，并显式设置 video_fps=1、video_max_frames=128、video_force_sample=False：先按约 1 FPS 取帧，超过上限才均匀采样 128 帧。短视频可能不足 128 帧。因此，准确名称是“发布适配器、1 FPS/最多 128 帧设置”，不能仅因 67.55 接近模型卡 67.5 就认定逐项复现了论文的固定均匀 128 帧配置。发布仓库启动脚本的 num_frames 默认值还是 64，参数值必须明确记录。

Qwen 本地匹配同一选帧函数的源视频帧；其原生 temporal patch 所需的偶数帧补齐仅重复最后一帧。每帧 min_pixels=65536、max_pixels=131072；非思考模式，贪心解码，16 个新 token。两模型原生视觉处理和计算量没有被强制统一。

## EASI 与约 55 分的外部成绩

来源：

- SenseNova-U1 表 3：`https://arxiv.org/html/2605.12500v1`，Qwen3.5-9B 为 55.67，注明使用 EASI，星号说明 Qwen 使用 128 帧。
- EASI 验证表：`https://raw.githubusercontent.com/EvolvingLMMs-Lab/EASI/main/docs/Benchmark_Verification.md`
- EASI 子模块指针：`https://api.github.com/repos/EvolvingLMMs-Lab/EASI/contents/VLMEvalKit`
- 本次读取时该指针为 ba60606e641f91c5875e65c60757976575ecd2b0；其 VSI 实现：`https://raw.githubusercontent.com/EvolvingLMMs-Lab/VLMEvalKit/ba60606e641f91c5875e65c60757976575ecd2b0/vlmeval/dataset/vsibench.py`

该 EASI/VLMEvalKit 实现与原作者并非完全相同：数值题提示要求一个浮点数（原作者默认单词或短语），选择题拼接不含原作者的 Options: 行；支持 uniform_tail/uniform/chunk_center 多种采样；评分由 build_mcq_score_fn/build_na_score_fn 根据 judge_kwargs 构建，不能由“使用 EASI”四个字确定实际答案提取器。它的八类任务宏平均结构与原作者一致。该版本不是已经确认的 55.67 运行提交，不应把当前实现细节自动当作那次实验的全部参数。

EASI 验证表报告 Cambrian-S-7B 在 VSI-Bench_32frame 上，Official Code 63.61、VLMEvalKit 62.93、lmms-eval 63.48。该表也报告 Qwen2.5-VL-7B 的 128 帧配置中，Official Code 33.50 与 lmms-eval 38.67 有差距。这些是维护者报告的其他实验结果，提示帧数、适配器和后端配置需要核对；它们不是本地同模型受控消融，不能用于计算本次差距的原因或贡献。

## 可支持的结论

- 本地 67.55 对 61.27 支持同一套已记录任务协议和源视频选帧下的比较。
- 不能把 Cambrian 67.5 与外部 Qwen 55.67 直接相减并称为同配置能力差距。
- 不能由分数接近推定完整复现，也不能由不同框架产生差距就推定一方评分不规范。
- 若要量化协议影响，需要双方各自使用相同的固定均匀 32 帧和 128 帧方案，并固定数据、提示词、解码、解析及各自原生处理器参数，作受控对照。此文档没有启动该对照。

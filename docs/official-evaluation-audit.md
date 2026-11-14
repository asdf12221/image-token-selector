# 官方评测协议核对与重跑

日期：2026-10-24。正式新结果目录：`results/official-aligned-20261024/`。

## 结论与适用范围

本次统一入口为 `scripts/run_official_evaluation.py`，调度器为 `scripts/supervise_official_evaluations.py`。已逐项核对下表 14 个本地可测配置的数据划分、提示词、图像顺序、输出预算、答案解析和聚合。旧两个 Qwen 入口已委派到新入口，拒绝改变帧数、分片或输出长度的旧参数。旧结果保留，但其根目录的 `protocol_audit.json` 标记为旧配置，不再当作官方复现。

“采用官方协议”不表示分数已经复现：正式分数必须等待全量完成。对没有官方 Qwen3.5/Cambrian 原生适配器的任务，使用作者消息协议或所列 lmms-eval 参考实现，模型侧适配参数另行记录；不能声称作者为这两个模型公布了这些配置。BLINK 原作者曾使用 GPT-3.5 进行自由文本选项映射，本次使用固定 lmms-eval 本地解析器，宏平均与作者一致，但不把自由文本映射视为逐条等价的官方裁判复现。3DSRBench 同样采用 lmms-eval 本地答案解析，不调用原作者 VLMEvalKit 的 OpenAI 备选裁判。

## 每个任务

| 配置 | 条数 | 提示词/预处理/计分依据 | 输出上限（token） | 主指标与注意事项 |
|---|---:|---|---:|---|
| VSI-Bench | 5,130 | Cambrian-S 发布仓库自带 VSI 工具及 YAML | 16 | 八类任务 Accuracy/MRA 宏平均；直接返回官方评分函数结果 |
| CV-Bench | 2,638 | lmms-eval CV-Bench 默认 YAML、提示词、解析器 | 1,024 | `official_source_weighted` = 0.5 × ((ADE20K + COCO)/2 + Omni3D)；另报 micro |
| MMVP | 300 | lmms-eval MMVP 默认模板及评分；本地持久化图像 | 16 | `pair_accuracy` 为成对全对，另报逐题准确率；答案表保留参考实现的 99/100、279/280 修订 |
| BLINK val | 1,901 | lmms-eval 默认提示词及解析；作者 `eval/evaluate.py` 核对总分 | 1,024 | `official_macro_accuracy` 为 14 子任务宏平均，另报 micro；自由文本映射差异见上文 |
| EmbSpatial-Bench | 3,640 | lmms-eval 默认 YAML/提示词/解析 | 1,024 | accuracy；不混入 EmbSpatial-SFT |
| MMSI-Bench | 1,000 | lmms-eval 作者接入任务；保留双反引号包字母的 post prompt | 2,048 | average 及原始任务分数；按默认 YAML，非其他模型的专用覆盖项 |
| 3DSRBench circular | 11,686 | 官方 circular TSV + lmms-eval 默认提示词/本地解析；核对作者 circular 汇总脚本 | 4,096 | `official_overall`/`circular_accuracy`：同一 qid 去末尾轮换编号后全部正确；flip 分开。C/D 空值不显示为空选项；另报 vanilla/flip/flip+circular 和 circular 类别分项 |
| MultihopSpatial test | 4,500 | lmms-eval 参考提示词、归一化 xyxy 框、统一 0–1000 尺度转换 | 512 | 同时报 mcq_acc、acc50iou、avg_iou；不能将选择正确当定位正确 |
| SpinBench | 2,739 | 作者原始 problem 与 `<image>` 交错顺序、128 token、官方正则 | 128 | accuracy；无额外 strict 提示词 |
| MindCube tinybench | 1,050 | 作者 `MindCube_tinybench_raw_qa.jsonl`、Qwen 消息顺序和评测模块 | 4,096 | 按作者 setting 的 include_in_overall 过滤；此项仅 tinybench，不宣称全 MindCube 已测 |
| SSI-Bench | 1,000 | 作者 prompt/taxonomy、原样抽取的 list/pairwise 解析函数；参考作者 Qwen3VL 预算 | 32,768 | exact accuracy 与 pairwise accuracy；保留推理要求，不附加短答指令 |
| SpaceCast-Bench direct | 3,862 | 作者 protocol.py 原生 system/user、图像最长边 1280/JPEG90、直接作答解析与失败重试 | 3,072 | `macro_type_accuracy` 为 16 个 (level,type) 宏平均；另报 micro。解析失败按作者默认额外请求两次，无效回答计错 |
| PerceptionBench | 3,000 | 作者 build_messages 对应 system/占位符、无 hint 增补；官方 judge_prompt | 65,536 | 仅完成生成及导出裁判输入，`predictions_complete_judge_pending`；不下载 GPT-oss-120B，不报最终准确率 |
| SpatiaLQA | 9,605 | 作者 zero_shot.txt 与 example.json 原样 format；图像来自持久化目录 | 32,768* | 仅生成及导出作者 id_output/解析后的 answer，语义步骤匹配和正式指标待官方裁判流程 |

\* SpatiaLQA 作者 API 没有固定 max_tokens；32,768 是本地原生适配预算，不能称为作者指定值。SSI/MindCube 的预算来自作者的相关 Qwen 适配实现，也不表示作者为 Qwen3.5/Cambrian 单独给出了复现设置。PerceptionBench 不指定采样温度时由 API 决定，本地使用确定性解码，这是显式模型适配选择。

VSR-zero-shot 尚缺所需 COCO 图像，本轮不伪造运行或完整分数。MindCube 只安排已有的正式 tinybench 配置。未来补全其他配置后需单独记录数据与评测协议。

## Cambrian-S 修正

发布模型卡的 VSI-Bench 分数为 67.5，旧本地 40.22 不可称官方复现。已确认旧配置使用 16 帧且 miv_token_len 未设为官方启动脚本的 64；新配置为 maximum 128 帧、video_fps=1、video_force_sample=False、miv_token_len=64、si_token_len=729、qwen_2、FP16、anyres_max_subimages=9。官方是最多 128 帧，短视频按 FPS 采样可能更少，不能强制说每个视频都有 128 帧。

隔离环境 `.venv-cambrians-official` 使用 transformers 4.39.2、tokenizers 0.15.2、accelerate 0.34.2 等固定版本，直接加载未修改的 `third_party/cambrian-s/cambrian/` 发布模型代码。Torch 共享现有运行环境，因此不声称全部底层依赖与作者训练环境完全一致。checkpoint 的 RoPE=1e6 已核对；没有证据证明旧分数由 RoPE 错误造成。

多卡时 GPU 0 专用于视觉编码器，其余卡分配语言模型层，特征搬到 embedding 所在卡；单卡走相同模型类。没有为 OOM 降帧、降图片分辨率、缩短输出预算或量化。生成仅计算最后位置 logits，缓存最近一个视频的预处理和视觉特征。验证样本上禁用这些优化后答案完全一致。抽查 patch embedding、首层 attention、末端层 MLP 的视觉权重，与发布 checkpoint 在 FP16 下逐元素相同。

## Qwen3.5 适配

BF16、SDPA、enable_thinking=False，原生 processor/chat template，图像使用 processor 默认分辨率，不再擅自把全部图像压到 1,048,576 像素。视频每帧 max_pixels=131072、min_pixels=65536。按用户进一步要求，Qwen VSI 已改用 `scripts/run_qwen_matched_vsibench.py`：直接调用 Cambrian-S 发布脚本的选帧函数，1 FPS、最多 128 帧，输入相同原视频帧；Qwen 原生 temporal patch 需要偶数帧时仅重复最后一帧，并记录 selected_frame_indices / selected_frame_count / processor_frame_count。原固定 128 帧的 Qwen VSI 预测已归档于新 campaign 的 archive/，不参与对比。模型处理器、视觉 token 数和图像分辨率仍依各自原生实现，因此不能声称相同计算量，也不能声称是官方 Qwen3.5 榜单配置的完整复现。多卡采用 device_map 分层，权重不量化。

## 验证与调度

- `results/official-aligned-20261024/protocol_validation.json`：14 项的真实首样本加载、消息构造、评分与汇总函数检查；CV 覆盖所有来源的汇总，另检查 circular 分组。
- `adapter_validation.json`：Cambrian 双卡单图、交错多图、视频缓存冷/热/重算答案对比、最后位置 logits 优化开关对比和视觉权重抽查。
- Qwen SSI-Bench 已在双卡完成两个试跑样本，均未用完输出预算；试跑目录在本任务临时目录的 `outputs/validate-qwen-ssi`，试跑不产生完整分数。
- `scheduler_validation.json`：模拟 worker 退出码 42，确认从单卡切双卡、第二次完成。它验证调度逻辑，不等于真实长样本不会再 OOM。
- 新任务默认占用经 nvidia-smi 确认为空闲、无计算进程且已用显存 <512MiB 的卡；OOM 后 1→2→4→8（受卡池规模限制）等待空闲卡并从逐题 checkpoint 续跑，不抢占已有进程。
- 每条输出立即 flush/fsync；源代码摘要与配置不一致则拒绝混合断点。只有全量覆盖才生成正式指标；失败明确记录，达到所有 GPU 仍 OOM 则报 failed_oom_at_max_gpus。
- 新进程日志/临时缓存在 `/tmp/codex-icml2027-official-eval-gWVlrJGM/`；运行中保留 `.active`。用于模型加载的 SigLIP 权重持久化在 `models/vision-cache/`，不包含登录信息或会话配置。
- 持续状态为 `results/official-aligned-20261024/campaign_status.json`，每个任务另有 config/model_config/progress/predictions/summary 文件。

## 来源与重建

`evaluation/source_manifest.json` 保存源 ZIP SHA256、ZIP 内 Git 提交注释（存在时）、参考 lmms-eval 版本、评分文件 SHA256 和下载 manifest 摘要。数据原始版本见各 `datasets/*/download_manifest.json`，新增 circular TSV 等见补充数据清单。Cambrian 发布代码、SSI、SpaceCast、MindCube 与已有作者仓库放在 `third_party/`。

`requirements/*-evaluation-runtime.txt` 保存本机已安装包版本；`requirements/cambrians-official-overlay.txt` 是需要覆盖旧基础环境的固定依赖，`scripts/setup_cambrians_official_env.sh` 创建隔离环境并引用现有 `.venv-vsibench` 的大包。该环境依赖基础环境保留，不能单独移动。重建基础环境时应使用锁文件固定版本，避免直接升级 transformers 影响旧模型代码。

运行：

```bash
.venv-vsibench/bin/python -u scripts/supervise_official_evaluations.py \
  --output results/official-aligned-20261024 \
  --tmp /tmp/codex-icml2027-official-eval-gWVlrJGM
```

`--models`、`--tasks`、`--gpus` 可缩小任务池。监督器有文件锁，重复启动同一 campaign 会被拒绝。PerceptionBench 完成后导出 `official_judge_inputs.jsonl`；SpatiaLQA 导出 `id_output_0_end.json` 与 `0_end.json`。这些文件可接作者后续流程，但导出不代表裁判已运行。

## 同标准能力对比（2026-10-24 更新）

监督器每 60 秒更新 `results/official-aligned-20261024/model_comparison.md` 和 `.json`。只在双方完整覆盖、相同任务/题目索引、提示词/评分代码摘要、参考清单摘要和输出预算一致时展示比较；VSI 额外要求 Qwen 的 matched-official-vsi-frames-v1 适配凭据。匹配版入口使用独立 `adapter_override.json` 记录扩展代码和官方选帧函数 SHA256，主评测与其他任务的源代码保持相同。Qwen 仍为用户此前选定的非思考模式。

主表使用各 benchmark 的主指标，另保留分项差值；不把不同任务的百分比简单平均成综合能力分。MMVP 额外比较每个图像对的双方全对/仅一方全对/双方都错。首个完整比较为 MMVP：Qwen 70.00% 对 Cambrian 60.67%（150 对，300 道题），差 +9.33 个百分点；双方都对 78 对，仅 Qwen 对 27 对，仅 Cambrian 对 13 对，双方都错 32 对。这一结果只支持 MMVP 上的比较，整体结论等待其他任务完成。

可直接运行 `scripts/summarize_model_comparison.py` 更新报告。Qwen VSI 应使用监督器、`run_qwen_evaluations.py`、兼容单任务入口或 `run_qwen_matched_vsibench.py`；底层 `run_official_evaluation.py` 单独直调的默认 Qwen 视频适配保留为早期固定帧参考，不能作为当前匹配选帧对比结果。BLINK/3DSR 的作者云端解析差异与语义裁判待处理项仍明确标注，不以本地参考分冒充完全一致的官方裁判分。

## 后台持续监督（2026-10-24）

`scripts/monitor_evaluation_campaign.py` 每 60 秒记录评测进度、GPU 使用、下载进度及评分待复核项到 `results/official-aligned-20261024/supervision_status.json`；告警变化和恢复操作追加到 `supervision_events.jsonl`。当前用户 cron 每分钟调用 `--ensure-running`，文件锁防止重复监控；原有每天 03:15 临时文件清理任务保留。

评测监督器退出时自动恢复当前 campaign 并接管原 worker；OOM 扩卡继续由原监督器处理。下载器退出或连续 20 分钟无字节增长时，使用原临时目录、固定 revision 和断点恢复；每类恢复每小时最多 3 次，超过后记录告警。评测进度长时间不变仅告警，不终止 worker。全部已授权评测和下载结束后监控进程退出，cron 检查不会重新启动已完成工作。Qwen2.5-VL-7B 目前仅下载，不加入评测。

Cambrian CV-Bench 存在答案解析复核项：参考解析器把以 “The” 开头的长回答取为 T。`score_review.json` 已阻止该分数进入能力对比；保留原始输出，待核对作者答案映射流程后再评分。监控持续记录该项，不能把当前参考分当作已确认的模型能力。

## VSI 多副本策略（2026-10-24 14:46 更新）

已用待评测数据中的完整 128 帧视频实测容量，记录在 `parallel_capacity_validation.json`。Cambrian 单卡在 row 2386 发生真实 OOM（已分配峰值 23,128 MiB，另申请 2.03 GiB 失败）；相同样本双卡成功，已分配峰值分别为 15,330/17,347 MiB。Qwen 在 row 2070 单卡成功，已分配峰值 20,153 MiB。这些是具体样本的测量，不保证所有后续视频均有相同显存需求。

`scripts/run_parallel_vsibench.py` 据此启动 Cambrian 两个双卡副本、Qwen 四个单卡副本。每模型保留四卡预算，同一视频的剩余题目分到同一副本；完整模型在每个副本中独立推理。仅发生真实 OOM 的副本按 1→2→4 卡重试未完成题目，不减少帧数、分辨率或输出预算。已完成预测沿用原断点。

各副本写独立 journal，控制进程按题号唯一合并到原预测文件；全量 5,130 题且无缺失后，调用原入口进行最终汇总。原 `evaluation/`、主 runner 和匹配选帧适配源码摘要保持原值，新增执行策略与容量记录独立留存。控制进程退出时，其副本接收终止信号；后台监控恢复控制进程后从独立记录合并续跑。其余 17 项评测继续暂停。

## Qwen VSI 55 分参考值的来源核对（2026-10-24）

本次 Qwen3.5-9B VSI 全量结果为 61.2732%，定义为匹配 Cambrian-S 发布选帧、提示词和评分入口的本地对比结果。它不表示复现 Qwen 官方榜单或 EASI 中约 55 分的配置。

已核实的公开来源：SenseNova-U1 技术报告（arXiv:2605.12500v1，表 3）报告 Qwen3.5-9B 为 55.67，采用 EASI，星号注明 Qwen 使用 128 帧；报告正文公布通用采样参数 temperature=0.6、top_p=0.95、top_k=20。该报告没有提供足以在本轮核对中唯一确定 Qwen 专用思考开关、全部输出预算及抽帧细节的信息，不能由通用描述推定其 Qwen 运行配置。Taichu-AI/ZDTaichu5.0-9B 发布仓库另报告 55.68，并明确为空间任务增加推理和 boxed 答案格式要求。所检查的 Qwen 官方 Qwen3.5-9B 模型卡未列 VSI-Bench 成绩。

本次本地设置为 1 FPS、最多 128 帧、Qwen 原生处理器、非思考模式、贪心解码、16 个新 token，使用 Cambrian 发布的 VSI 解析及八类任务汇总。对外部 55.67/55.68 的完整运行配置尚未逐项对齐；不能把 61.27 与其约 5.6 个百分点的差异解释为能力提升，也没有受控对照证明某个参数单独解释全部差距。原始全量预测和配置继续保留。

## 用户指定的原作者规则、32 帧重测（2026-10-24 16:19 启动）

Qwen3.5-9B 独立重测入口为 `scripts/run_qwen_vsi32.py`，正式目录为 `results/vsibench-author32-qwen35-20261024/qwen3_5/vsibench/`。固定源代码仓库 vision-x-nyu/thinking-in-space，提交 `51e089c3ae69b9435e9489058610f5b3964c56a8`；源码和 SHA256 清单保存在 `third_party/thinking-in-space-vsi32/`。直接执行原作者的提示词、答案解析、评分和汇总函数；视频从首帧到尾帧均匀取 32 帧。Qwen 使用原生处理器，非思考、贪心、最多 16 个新 token，每帧像素设置继续明确保留为 65536–131072，属于本地模型适配参数。

本次使用 GPU 0/1/2/3 上的 4 个完整单卡模型副本，按视频分配题目；实际 OOM 时扩卡。任务有独立监督进程、逐题断点、唯一题号合并及全量覆盖检查。旧 128 帧结果和原 campaign 的 17 项暂停任务保留。临时日志及缓存目录为 `/tmp/codex-icml2027-qwen-vsi32-2o163om1`，完成后移除 `.active`。详细说明见 `results/vsibench-author32-qwen35-20261024/README.md`。

# 脚本入口

在项目根目录执行脚本。当前运行任务的参数及卡号以 `results/official-aligned-20261024/campaign_status.json` 为准。

| 用途 | 脚本 |
|---|---|
| SpinBench 一步 Pre-IG 均值替换 + 换序（主入口） | `run_spinbench_pre_ig_mean.py` |
| Cambrian-S-7B 下载 | `download_cambrian_s_7b.py` |
| Qwen3.5-9B 下载 | `download_qwen35_9b.py` |
| Qwen2.5-VL-7B-Instruct 下载与断点续传 | `download_qwen25_vl_7b.py` |
| Qwen 基础环境安装 | `setup_vsibench_env.sh` |
| Cambrian 兼容环境安装 | `setup_cambrians_official_env.sh` |
| 任务调度、空闲卡分配与 OOM 扩卡 | `supervise_official_evaluations.py` |
| VSI 按视频分组、多副本并行及结果合并 | `run_parallel_vsibench.py` |
| 后台状态记录与进程恢复 | `monitor_evaluation_campaign.py` |
| 单任务参考协议评测 | `run_official_evaluation.py` |
| Qwen VSI 官方匹配选帧入口 | `run_qwen_matched_vsibench.py` |
| Qwen3.5 VSI 原作者提示词/评分、固定均匀 32 帧及独立监督 | `run_qwen_vsi32.py` |
| 模型对比汇总 | `summarize_model_comparison.py` |
| SpinBench 50 步 IG，单卡独立实验 | `run_visual_ig_ablation.py` |
| 八组 IG 实验排队与显卡分配 | `run_visual_ig_campaign.py` |
| IG 结果复算、排名与保留掩码审计 | `summarize_visual_ig_ablation.py` |
| SpinBench 均衡选项打乱、完整解释与逐题复核 | `run_balanced_option_evaluation.py` |
| 选项重测全量映射/评分审计、浏览器与报告 | `analyze_balanced_option_evaluation.py`、`export_balanced_option_review.py`、`report_balanced_option_evaluation.py` |
| 作者原始评分重放与 Qwen3.5 推理脚本兼容性检查 | `replay_spinbench_official_scoring.py`、`audit_spinbench_official_inference.py` |
| 十题原图 / Gold-positive 均值替换答题与描述对照 | `run_answer_description_comparison.py`、`audit_answer_description_comparison.py`、`recheck_description_image_count.py` |
| 11 benchmark / 112 任务 image token 打乱筛查、独立图片复测及评分审计 | `run_cross_task_image_shuffle.py`、`launch_cross_task_image_shuffle.py`、`prepare_image_shuffle_confirmation.py`、`report_cross_task_image_shuffle.py`、`audit_cross_task_image_shuffle.py`、`finalize_cross_task_image_shuffle.py` |
| projector 前后 Gold-IG 固定 256 题对照及顺序调度（最多四卡） | `run_preprojector_gold_ig.py`、`launch_preprojector_gold_ig.py`、`report_preprojector_gold_ig.py`、`continue_shuffle_then_preprojector.py` |
| 全候选 IG 选区交集推理及每图等数量随机对照 | `run_shared_option_tokens.py` |
| SpinBench 关键物体定位、裁剪复核与等预算 token 保留 | `run_object_region_ablation.py` |
| 关键物体实验：先三题验证，再排队全量运行 | `run_object_region_campaign.py` |
| 关键物体选区、向量、评分与基线对比审计 | `summarize_object_region_ablation.py` |
| Qwen 兼容批量/单任务入口 | `run_qwen_evaluations.py`、`evaluate_qwen_benchmarks.py` |
| 过期任务临时目录清理 | `cleanup_codex_tmp.sh` |

## 运行环境

管理脚本及 Qwen 评测使用 `.venv-vsibench/bin/python`，Cambrian 评测使用 `.venv-cambrians-official/bin/python`。安装脚本会修改环境，应在安排环境重建时运行。

## 评测说明

2026-11-02 的 [IG 保留实验](../docs/visual-ig-retention.md) 使用 GPU 0–3，独立状态见
`results/visual-ig-spinbench-50steps-20261102/run_status.json`。每卡完整评测 2739 题；
两种目标各有 10%、25%、50%、75% 四个保留比例，均为 50 步积分。

此前 Qwen VSI 的 Cambrian 匹配选帧使用 `run_qwen_matched_vsibench.py`。2026-10-24 用户另行指定的原作者规则、固定均匀 32 帧重测使用 `run_qwen_vsi32.py`，结果位于 `results/vsibench-author32-qwen35-20261024/`，与旧 128 帧结果独立。直接调用底层评测入口的旧视频适配不能替代这两种协议。详细设置见 [评测审计](../docs/official-evaluation-audit.md)。

调度器恢复现有 campaign 时读取其中的队列与暂停记录。`--tasks` 用于添加尚未记录的任务；暂停列表中的任务需明确恢复后才参与调度。

监控入口 `monitor_evaluation_campaign.py --ensure-running` 已由 cron 每分钟调用；临时目录清理在每天 03:15 运行。规则见 [AGENTS.md](../AGENTS.md)。

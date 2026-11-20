# 评测结果

主线实验的发布快照见[一步 Pre-IG 均值替换全量结果](../docs/reports/frozen-pre-ig-20261120/report.md)。逐题输出留在本地。

| 位置 | 用途 |
|---|---|
| [object-region-spinbench-20261103/](object-region-spinbench-20261103/) | 问题驱动的关键物体定位、裁剪复核、区域 token 保留；与完整视觉和等预算随机/IG 对照，先验证再排队全量 |
| [visual-region-spinbench-pilot-20261103/](visual-region-spinbench-pilot-20261103/) | 已完成的人工复核三题流程验证；保存 token 向量、网格位置和均值替换检查 |
| [visual-mean-ig-report-20261103/](visual-mean-ig-report-20261103/) | 既有随机均值替换与 Model/Gold-IG 全部比例的汇报和逐题配对复算 |
| [visual-ig-analysis-20261103/](visual-ig-analysis-20261103/) | Gold-IG 纠错的逐题复算、token 归因统计、数学解释与结论边界 |
| [visual-ig-spinbench-random-top10-20261102/](visual-ig-spinbench-random-top10-20261102/) | 保留 10%、50%、90%；其余位置随机复制同图 IG 前 10% Token 的原始特征，两种目标共六组 |
| [visual-ig-spinbench-keep90-20261102/](visual-ig-spinbench-keep90-20261102/) | 两种目标补测保留 90%，复用已完成的 50 步 IG 排名 |
| [visual-ig-spinbench-50steps-20261102/](visual-ig-spinbench-50steps-20261102/) | 两种目标的 50 步 IG 排名，逐图保留 10%、25%、50%、75%，每卡完整评测 |
| [visual-mean-spinbench-20261101/](visual-mean-spinbench-20261101/) | 随机选择视觉 token 进行逐图均值替换的已完成对照实验 |
| [vsibench-author32-qwen35-20261024/](vsibench-author32-qwen35-20261024/) | 用户指定的 Qwen3.5-9B VSI 固定均匀 32 帧重测；原作者提示词、解析和评分，独立监督 |
| [official-aligned-20261024/](official-aligned-20261024/) | 当前按参考协议运行的 campaign |
| `archive/legacy/Cambrian-S-7B-nonthinking/` | Cambrian 旧配置结果 |
| `archive/legacy/Qwen3.5-9B-nonthinking/` | Qwen 旧配置结果 |

## 当前 campaign

- `campaign_status.json`：已结束、运行、排队、暂停的任务及 GPU 分配。
- `supervision_status.json`：监控快照与当前告警。
- `supervision_events.jsonl`：告警变化和自动恢复事件。
- `model_comparison.md/json`：协议一致且完整的结果对比。
- `cambrians/<benchmark>/`、`qwen3_5/<benchmark>/`：配置、进度、逐题预测及完成后的汇总。
- `*/vsibench/parallel/`：单卡/双卡容量实测、并行策略、各副本独立预测记录及实时状态；汇总进程将唯一题号合并到原 `predictions.jsonl`。
- `parallel_capacity_validation.json`：本次 128 帧真实容量检查的显存峰值和 OOM 依据。
- `archive/`：本 campaign 内被替换的运行版本，例如早期固定选帧的 Qwen VSI。
- `scheduling_changes/`：人工调整调度前的状态快照。
- `*_validation.json`、`matched_vsi_sampling_check.json`：此前协议、适配和调度检查记录。

`score_review.json` 表示存在评分待复核项；`judge_pending` 表示生成已完成但官方裁判尚未运行。二者均需按报告说明解释。旧配置目录保留 `protocol_audit.json`，不作为官方复现分数。

历史文件内部的原始路径及运行参数保留用于溯源；2026-10-24 的目录移动对应关系见 [目录调整记录](../docs/directory-organization.md)。

2026-11-06：[全部候选共同 token 保留推理](shared-option-tokens-spinbench-20261106/README.md)，使用 10%、25%、50%、75% 原 IG 选区的逐图严格交集，包含每图等数量随机对照、原图和全均值控制。[选区重合分析](option-token-overlap-20261106/report.md) 记录该实验的选区统计。

# 实验索引

[主结果](experiment-results.md)和[失败实验](negative-results.md)给出当前结论；下列链接保留历史配置与分析。报告中指向被 Git 忽略的 `results/` 产物只在有原始结果的工作区可用。

| 方向 | 材料 |
|---|---|
| Gold-IG 保留、替换和跨数据集 | [跨模型实验总览](gold-ig-experiment-summary-20261115.md) · [保留定义](visual-ig-retention.md) · [跨 benchmark 协议](gold-ig-transfer-20261105.md) · [V 增强组合](gold-ig50-v2-combo-20261115.md) |
| 归因位置 | [projector 前后 256 题](preprojector-gold-ig-20261116.md) · [全量协议](full-preprojector-gold-ig-20261117-protocol.md) · [输入 patch 结果](patch-embedding-region-ig-20261118.md) · [输入 patch 协议](patch-embedding-region-ig-20261118-protocol.md) |
| Token 分布与机制 | [符号分布与抵消](gold-ig-distribution-20261115.md) · [逐层激活、白化及轨迹](positive-gold-ig-mechanisms-20261116.md) · [正 token 直接筛选](direct-token-selector-20261116.md) · [熵 IG 设计](entropy-ig-and-gold-positive-design-20261115.md) |
| 错题与输出行为 | [Gold-IG 错题](gold-ig-failures-20261116.md) · [选项均衡排列复核](balanced-option-evaluation-20261116.md) · [十题四条件](answer-description-ten-20261116.md) · [五题无选项](no-options-gold50-five-20261115.md) |
| 评测与协议 | [官方评分重放](gold-ig-official-scoring-20261116.md) · [Qwen3.5 官方推理适配](official-spinbench-qwen35-compatibility-20261116.md) · [官方评测审计](official-evaluation-audit.md) · [VSI-Bench 协议比较](vsibench-protocol-comparison.md) |
| 跨任务打乱 | [筛查与独立场景复测](cross-task-image-shuffle-20261116.md) · [benchmark 调研](benchmark-survey.md) |
| 历史干预报告 | [SpinBench 视觉 token 干预](reports/spinbench-visual-token-intervention-20261104/report.md) · [视觉 token 系列](reports/visual-token-series-20261105/report.md) · [区域保留](object-region-retention.md) |

复现入口：[脚本说明](../scripts/README.md) · [结果目录](../results/README.md) · [目录变更历史](directory-organization.md)。

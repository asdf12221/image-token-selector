# Image Token Selector

研究哪些视觉 token 有助于空间与视觉推理，以及能否在不知道测试答案时选出它们。

| 主要发现 | 结果 |
|---|---|
| **SpinBench 全量：projector 前 Gold-IG** | 2,739 题，原图 **66.52% → 81.23%**（保留前 50%，**+14.71 pp**）；相同保留规则下比 projector 后高 **2.74 pp**。 |
| **跨模型与数据集对照** | 旧评分协议下，projector 后 Gold-IG top50 在 SpinBench 两个模型上分别 **+11.98 / +11.54 pp**；MMVP 全量成对准确率 **70.00% → 77.33%**。 |
| **测试时不读答案：逐层轨迹重排候选** | 同一 benchmark 按共享图片分组交叉验证，直接选答案 **65.68% → 67.91%**；用它选择 token 再生成 **65.21%**。 |

Gold-IG 用标准答案计算归因，是 **oracle 对照**。目前没有可信证据表明无需测试答案的 token 筛选能提高全量自由生成准确率。不同评分协议的准确率不可直接横比。

- [主结果与对照](docs/experiment-results.md)：完整条件表、评测口径、跨模型与跨数据集证据。
- [失败实验与评测问题](docs/negative-results.md)：输入 patch、无答案筛选、V 增强、选项重排，以及 Gold-IG 后仍答错的原因。
- [Gold-IG 步数与速度](docs/reports/pre-ig-speed-20261118/report.md)：10 步归因约快 4.95 倍，但 top50 在独立留出集上下降 7.81 个百分点。
- [历史实验索引](docs/experiment-index.md)：归因机制、跨任务打乱、逐题分析、原始协议与复现入口。

## 复现

从仓库根目录运行。见 [脚本说明](scripts/README.md)、[评测代码](evaluation/)、[测试](tests/)和[依赖记录](requirements/)。按资源目录的 `download_manifest.json` 准备模型及数据；部分历史脚本需调整路径和设备。大体积预测、模型与数据默认留在本地；见[结果目录说明](results/README.md)。恢复历史任务前请核对原工作区路径与源码摘要。

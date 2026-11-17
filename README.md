# Image Token Selector

视觉 token 选择、归因、替换、区域分析与评测实验。此目录是独立仓库，代码、评测实现、测试、依赖记录和参考第三方代码均位于本目录。

实验报告：[Gold-IG 实验总结（2026-11-15）](docs/gold-ig-experiment-summary-20261115.md)，汇总跨模型、干预方式、目标答案对照、跨数据集与 SAE 分析结果。

分布分析：[Gold-IG 分布特征（2026-11-15）](docs/gold-ig-distribution-20261115.md)，包含完整数据的正负比例、贡献集中度、抵消程度、任务差异，以及统计图和逐题统计。

机制与无答案筛选：[正 Gold-IG token 分析（2026-11-16）](docs/positive-gold-ig-mechanisms-20261116.md)，包含逐层激活、白化、候选公共方向、答案读出轨迹，以及按共享图片隔离的监督与真实掩码实验。

直接 token 选择：[无正确答案的正 token 选择器（2026-11-16）](docs/direct-token-selector-20261116.md)，包含候选交集的数学保证、直接正负分类器、token 可视化及全部 2,739 题的真实生成结果。

残余错误：[Gold-IG 后仍答错的题（2026-11-16）](docs/gold-ig-failures-20261116.md)，包含全部错题浏览器、负 token 恢复、长生成评分审计和选项交换实验。

选项重测：[多次打乱与逐题复核（2026-11-16）](docs/balanced-option-evaluation-20261116.md)，包含全部 2,739 题的均衡排列、完整解释、映射投票、逐题复核和可筛选的原图/响应浏览器。

官方脚本核对：[官方评分重放](docs/gold-ig-official-scoring-20261116.md)与[Qwen3.5 推理适配审计](docs/official-spinbench-qwen35-compatibility-20261116.md)，区分作者原始评分、后端与 thinking 控制、图片顺序，以及尚未执行的 LMDeploy 引擎验证。

答题与描述对照：[十题四条件实验](docs/answer-description-ten-20261116.md)，包含原图、Gold-positive 均值替换后的完整回答与图片描述，以及单图描述的图数复核。

跨任务打乱：[image token 顺序敏感性实验](docs/cross-task-image-shuffle-20261116.md)，覆盖 11 个 benchmark、112 个任务分层及独立图片 / 已知场景复测。

归因位置对照：[projector 前后 Gold-IG](docs/preprojector-gold-ig-20261116.md)，固定 256 题、正值 / 前 50% / 随机及按合并组对齐的对照。

## 目录

- `scripts/`：实验、评测、分析及部分模型下载脚本；参见 [脚本说明](scripts/README.md)。
- `evaluation/`：评测实现及参考协议。
- `docs/`：实验说明和协议审计。
- `tests/`：测试。
- `requirements/`：原运行环境依赖记录。
- `third_party/`：评测依赖的第三方参考代码，请遵守各自许可证。
- `models/`、`datasets/`：运行资源及已有来源清单。
- `results/`：历史实验输出及后续实验结果。

## 运行和版本管理

从本仓库根目录执行脚本。按照 `requirements/`、`scripts/README.md`、`docs/` 和各资源的 `download_manifest.json` 准备 Python 环境、模型和数据；不是所有数据集都有自动下载脚本。模型、数据和实验结果体积较大，默认不纳入 Git，来源清单保留在版本控制中。历史结果文件保留原始路径与元数据，复制后不保证旧断点能直接恢复；需要恢复旧实验时请使用原工作区的路径并检查源码摘要。

本仓库不包含虚拟环境，也不依赖另一个项目的目录。部分历史脚本及文档可能记载旧机器绝对路径或假设特定 GPU、模型和数据布局，运行前应检查参数和路径。

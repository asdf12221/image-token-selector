# Pre-Projector 机理可视化与交互探索合集 (`Qwen3.5-9B`, 2026-11-29 ~ 2026-11-30)

本目录归档了围绕 `Qwen3.5-9B` Pre-Projector 视觉归因（`2×2` Spatial Merger 块内正负抵消、token 携带信息解耦、ViT 内部机制与语义解码）产出的全套静态高清图表、分析报告及独立交互式 HTML 探索工具。

> 对应无训练推理时主实验报告（Stages 1–4，SpinBench + BLINK，346 题官方自由生成验证）见：
> **[training-free-pre-ig-20261130/report.md](../training-free-pre-ig-20261130/report.md)**

---

## 目录索引

| 子目录 | 研究主题 | 报告 | 交互式 HTML 浏览器 | 概览图 |
| :--- | :--- | :--- | :--- | :--- |
| **`carried-info/`** | **携带信息解耦（BLINK + MMVP 5 例）**：分离保留 token 实际携带的图像内容与位置编码槽位 | [report.md](carried-info/report.md) | [carried_info_explorer.html](carried-info/carried_info_explorer.html) | [ci_overview.png](carried-info/ci_overview.png) |
| **`everyday-vision/`** | **日常视觉归因工作台（BLINK + MMVP 5 例）**：原图、Pre-IG 保留热图、跨层注意力与案例对比 | [report.md](everyday-vision/report.md) | [everyday_vision_workbench.html](everyday-vision/everyday_vision_workbench.html) | [ev_overview.png](everyday-vision/ev_overview.png) |
| **`semantic-decoding/`** | **Logit Lens 语义解码（SpinBench 5 例）**：逐 token 投射至词表解码保留与剔除 patch 的语义含义 | [report.md](semantic-decoding/report.md) | [semantic_decoding_explorer.html](semantic-decoding/semantic_decoding_explorer.html) | [sem_overview.png](semantic-decoding/sem_overview.png) |
| **`vit-mechanism/`** | **ViT 内部机制与 `2×2` Merger 块内抵消（SpinBench 5 例）**：层间范数、register outlier 与块内正负混叠 | [report.md](vit-mechanism/report.md) | [vit_mechanism_explorer.html](vit-mechanism/vit_mechanism_explorer.html) | [vit_overview.png](vit-mechanism/vit_overview.png) |
| **`attention-cases/`** | **解码器跨层注意力归因案例（SpinBench 5 例）**：保留/替换前后各层视觉注意力重分配 | [report.md](attention-cases/report.md) | [attention_explorer.html](attention-cases/attention_explorer.html) | [overview.png](attention-cases/overview.png) |
| **`unified-workbench/`** | **综合交互工作台**：整合 SpinBench 案例的注意力、ViT 机制与语义解码多视图 | — | [interpretability_workbench.html](unified-workbench/interpretability_workbench.html) | — |

---

## 配套生成脚本

全部数据提取与渲染脚本位于仓库 [`scripts/visualizations/`](../../../scripts/visualizations/) 目录，主实验脚本位于 [`scripts/run_tf_stage*.py`](../../../scripts/)。

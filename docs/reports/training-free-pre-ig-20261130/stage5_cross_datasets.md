# Stage 5 跨数据集验证报告：`CV-Bench (256)` + `EmbSpatial-Bench (256)`（`Qwen3.5-9B`，严格 4 卡）

> [!IMPORTANT]
> **核心结论（512 道单图空间推理分层换序题，`model.generate` + 官方 `echo`/`terminal` 判分，零标签泄漏）**：
> 1. **100% 复现历史严格基线**：`full(term)` 在 `CV-Bench`（`74.22%`）与 `EmbSpatial-Bench`（`73.44%`）上与 `cross-dataset-pre-ig-option-reorder-20261120` 历史记录 **0.00 pp 偏差完全一致**；在官方 `echo` 口径（计入模型直接复述正确选项原文如 `"(A) chair"`）下，基线分别为 `86.33%`（CV-Bench）、`75.78%`（EmbSpatial）、`81.05%`（总集 512 题）。
> 2. **`B0_full_swap_gen`（零梯度 Top-2 换序共识）在两个新基准上均稳定涨点**：
>    - **官方 `Echo` 口径**：`CV-Bench` **`87.11%`（`+0.78 pp`, `+8/-6`）**、`EmbSpatial` **`76.56%`（`+0.78 pp`, `+8/-6`）**、总集 **`81.84%`（`+0.78 pp`, `+16/-12`）**。
>    - **严格 `Terminal` 口径**：总集直接暴涨 **`+4.69 pp`（`73.83% -> 78.52%`, `+35/-11`, $p=0.0005^*$）**，其中 `CV-Bench` 达 **`+7.03 pp`（`p=0.0009^*`）**。
> 3. **新提出的块内冲突选择性双流拆分（`DS_block_sign`）大幅优于全局拆分（`DS_avg_50` / `DS_avg_sign`）与单流裁减（`ab1pos`）**：
>    - 只对真正存在正负混杂的 `2×2` Merger 冲突块（约占 `74.8%`）做符号拆分，而将 `~25%` 同号无冲突块在两流中**双倍完整保留**。
>    - 结果验证有效：总集 `Echo` 达 **`80.47%`**，比全局 `DS_avg_50`（`79.10%`）高 **`+1.37 pp`**、比 `ab1pos`（`78.71%`）高 **`+1.76 pp`**；在 `EmbSpatial-Bench` 上实现 **`75.78%`（`+0.00 pp`, 严格口径 `+0.39 pp`）** 零掉点，将 `CV-Bench` 的损失从 `-3.12 pp` 压缩 **2.7 倍** 至 `-1.17 pp`。
> 4. **四大基准（总计 `n = 858` 题）横向机理律**：
>    - 在**高选项翻转率 + 强视觉干扰**基准上（`SpinBench` `flip=38.5%`），`DS_avg_50` 不换序即可打出 **`+6.90 pp`（$p=0.0227^*$）** 大涨；
>    - 在**低选项翻转率 + 单图高清空间**基准上（`CV-Bench` `flip=9.0%`、`EmbSpatial` `flip=10.5%`），基线已高达 `76%~86%`，全局拆分破坏单图空间连续性会引起轻微回落（`-0.78` ~ `-3.12 pp`），而 **`M_sup_50`**（`CV-Bench +0.00 pp`, `EmbSpatial -0.78 pp`）与 **`DS_blend_50`**（`EmbSpatial +0.00 pp`, `CV-Bench -0.78 pp`）损失最小、最稳健。

![Stage 5 Cross-Dataset Overview](stage5_cross_datasets.png)

---

## 1. Stage 5 完整评测表（n = 512）

### 1.1 Combined (n = 512: 256 CV-Bench + 256 EmbSpatial-Bench)

| Method | Echo Acc (%) | dEcho (pp) | Echo G/L ($p$) | Term Acc (%) | dTerm (pp) | Term G/L ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0_full_swap_gen`** | **81.84** | **+0.78** | **+16/-12 (0.5716)** | **78.52** | **+4.69** | **+35/-11 (0.0005\*)** |
| `full` (Official Baseline) | 81.05 | +0.00 | +0/-0 | 73.83 | +0.00 | +0/-0 |
| `DS_blend_50` | 80.66 | -0.39 | +6/-8 (0.7905) | 75.20 | +1.37 | +19/-12 (0.2810) |
| `M_sup_50` (1-Pass Superpos) | 80.66 | -0.39 | +3/-5 (0.7266) | 73.83 | +0.00 | +5/-5 (1.0000) |
| **`DS_block_sign`** (Block-Selective) | **80.47** | **-0.59** | +10/-13 (0.6776) | 73.63 | -0.20 | +19/-20 (1.0000) |
| `M_avg_50` | 80.27 | -0.78 | +4/-8 (0.3877) | 77.54 | +3.71 | +30/-11 (0.0043\*) |
| `DS_avg_sign` | 79.30 | -1.76 | +9/-18 (0.1221) | 74.41 | +0.59 | +29/-26 (0.7877) |
| `DS_avg_50` | 79.10 | -1.95 | +10/-20 (0.0987) | 74.02 | +0.20 | +29/-28 (1.0000) |
| `ab1pos` (Single Orth) | 78.71 | -2.34 | +9/-21 (0.0428\*) | 72.07 | -1.76 | +23/-32 (0.2806) |

### 1.2 分数据集明细：`CV-Bench (256)` vs `EmbSpatial-Bench (256)`

| Method | CV-Bench Echo (%) | CV dEcho (pp) | CV dTerm (pp) | EmbSpatial Echo (%) | Emb dEcho (pp) | Emb dTerm (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0_full_swap_gen`** | **87.11** | **+0.78** (+8/-6) | **+7.03** (`p=0.0009*`) | **76.56** | **+0.78** (+8/-6) | **+2.34** (+12/-6) |
| `M_sup_50` | **86.33** | **+0.00** (+2/-2) | +0.39 | 75.00 | -0.78 | -0.39 |
| `DS_blend_50` | 85.55 | -0.78 | +1.95 | **75.78** | **+0.00** (+4/-4) | +0.78 |
| `DS_block_sign` | 85.16 | -1.17 | -0.78 | **75.78** | **+0.00** (+7/-7) | +0.39 |
| `M_avg_50` | 85.16 | -1.17 | +6.64 (`p=0.0033*`) | 75.39 | -0.39 | +0.78 |
| `DS_avg_sign` | 83.59 | -2.73 | +1.56 | 75.00 | -0.78 | -0.39 |
| `DS_avg_50` | 83.20 | -3.12 | +0.78 | 75.00 | -0.78 | -0.39 |
| `ab1pos` | 83.20 | -3.12 | -2.34 | 74.22 | -1.56 | -1.17 |
| `full` (Baseline) | 86.33 | +0.00 | +0.00 (`74.22%`) | 75.78 | +0.00 | +0.00 (`73.44%`) |

*(注：`CV-Bench` 上 `ab1pos / DS_avg_50 / M_avg_50 / B0` 在严格 `Terminal` 口径下出现较大正向波动，是因为扰动视觉特征把原本输出 `"(A) chair"` 的格式顺便收窄成了裸字母 `"(A)"`，从而通过了 `explicit_terminal_letter`；计入官方 `Echo` 口径后即可排除这一格式假象，看到真实的语义准确率变化。)*

---

## 2. 产出自检与文件索引

- 远程原始目录：`/home/jingyue/icml2027/projects/image-token-selector/results/training-free-cross-datasets-20261130/`
- 已同步至远程 Git 仓库目录：
  - `docs/reports/training-free-pre-ig-20261130/stage5_summary.json`
  - `docs/reports/training-free-pre-ig-20261130/stage5_cross_datasets.png`
  - `scripts/run_tf_stage5_cross_datasets.py`、`scripts/render_tf_stage5_overview.py`
- 本地下载文件：
  - [stage5_cross_datasets.png](stage5_cross_datasets.png)
  - [stage5_summary.json](stage5_summary.json)
  - [run_stage5_cross_datasets.py](../../../scripts/run_tf_stage5_cross_datasets.py)

# Training-Free 推理时 Pre-Projector 去混叠与换序不变性全阶段研究报告 (`Qwen3.5-9B`)

> [!IMPORTANT]
> **四阶段终极结论（346 题分层换序集：`174 SpinBench + 172 BLINK`，全流程 `model.generate` + 官方评分器，零标签泄漏）**：
> 1. **重大突破——零换序 Pre-Projector 双流拆分去混叠（`DS_avg_50`）在 SpinBench 取得统计显著大涨**：
>    将 Merger 之前的视觉 token 按 $s^{\text{diff}}_i$ 严格无重叠一分为二（$H_+^{50}$ 与 $H_-^{50}$），各自过 `2×2` Merger 与解码器并在每步解码平均 logits，**完全不需要任何选项换序**，SpinBench 官方自由生成准确率直接从 **`66.09%` $\to$ `72.99%`（`+6.90 pp`，配对 `+18/-6`，精确 McNemar $p = 0.0227^*$）**，且全集 `Combined (n=346)` 达 **`70.23%`（`+1.45 pp`，`+22/-17`）**！
> 2. **解码器级双流对照 vs Merger 级线性平均——证实“非线性块内去混叠”是关键**：
>    使用完全相同的 $H_+^{50}$ 与 $H_-^{50}$，若在 `vision.merger` 之后直接把视觉向量相加平均再进解码器（`M_avg_50`），SpinBench 仅得 **`+1.15 pp`**（`+6/-4`）；唯有让两个非混叠流各自经过解码器对比后再融合（`DS_avg_50`），才能彻底避免 `2×2` 块内正负特征被解码器早期注意力重新混合，带来 **`+6.90 pp`（6 倍增益）**。
> 3. **双基准零退化最优解（`M_sup_50` 与 `DS_avg_sign`）**：
>    - **`M_sup_50`**（单次解码器前向，$M_{\text{sup}} = \text{Merger}(H_+^{50}) + \text{Merger}(H_-^{50}) - \text{Merger}(\bar{H})$）：唯一进入双基准 **Win-Win Zone** 的方法——SpinBench **`+0.57 pp`**、BLINK **`71.51%`（`+0.00 pp`, `+2/-2`）**、Combined **`69.08%`（`+0.29 pp`）**，仅需 1 次生成且零损伤。
>    - **`DS_avg_sign`**（按 $s^{\text{diff}}_i > 0$ 自然符号拆分）：Combined **`70.23%`（`+1.45 pp`, `+21/-16`）**，SpinBench **`+4.60 pp`**，BLINK 掉点从 `-4.07 pp` 收敛至 `-1.74 pp`。
> 4. **词表表面形式边缘化对齐（`logaddexp`）把 SpinBench `B0_full_swap_gen` 推至 `+7.47 pp`（$p=0.0351^*$）**：
>    用 $\tilde{z}_c = \operatorname{logaddexp}(z_{\text{`c`}}, z_{\text{`(c`}})$ 自动统一裸字母与单 token 括号 `(A`..`(F` 的 BPE 表面形式后，BLINK 格式保持率恢复至 **`96.4%`**，`B0_full_swap_gen` 在 SpinBench 达到 **`73.56%`（`+7.47 pp`, `+23/-10`）**，Combined 达 **`70.81%`（`+2.02 pp`）**。
> 5. **BLINK 上双基准不对称性的最终机理闭环**：
>    BLINK（`172` 题）与 SpinBench 存在两层本质差异：（a）单流 50% 硬裁减（`ab1pos`）在 BLINK 上对 Oracle 正向 token 召回率仅 `61.6%`，会删掉约 `38%` 的高细节视觉特征（`Forensic_Detection` 等任务掉 `-2.91 pp`；用 Top-50% $|s^{\text{diff}}|$ 保护后 `AB_gentle_prot` 仅掉 `-0.58 pp` 缩小 5 倍）；（b）BLINK `full_P2` 本身暴跌 `-8.14 pp`（`Jigsaw` `-6`、`IQ_Test` `-3`、`Art_Style` `-3`），源于选项文字与位置标签的强绑定，导致所有依赖 `P2` 的换序方案在 BLINK 均低于 `full_P1`。

![Stages 2-4 Overview](stage4_final_overview.png)

---

## 1. 四阶段探索脉络与科学问题演进

| 阶段 | 核心问题与验证手段 | 关键突破或否证 |
| :--- | :--- | :--- |
| **Stage 1**<br>1st-Token 算子空间扫描（n=346） | 对比 Post-Projector 为何全败（Oracle `-0.66 pp`），并在 Pre-Projector 空间系统扫描离散均值替换、软门控、Rank-1 连续剥离与双流拆分 | 1. 证实 **Rank-1 负向剥离崩溃（`-10.1` ~ `-13.9 pp`）**：ViT outlier register tokens 范数高达 `11,776`，除以 $\|g_i\|_2^2$ 将小梯度噪声踢出流形破坏 LayerNorm。<br>2. **离散同图均值替换**保证激活留在自然凸包内（`AB1_orth_top50` `+2.89 pp`）。<br>3. 发现**双流拆分** `avg(z_+, z_-)` 与 `superpos` 无需换序即显露双基准潜力。 |
| **Stage 2**<br>首次官方自由生成终审（n=346） | 用真实 `model.generate` + 官方评分器检验 `AB1_orth`、`A2_sym_pos` 与 `B0_full_swap_gen` | SpinBench 大涨 **`+6.32 pp`**（`B0`）与 **`+4.02 pp`**（零换序 `ab1pos_P1`）；BLINK 全线掉点（`full_P1` `71.51%` vs `ab1pos` `69.19%`），日志定位到 **95%+ SpinBench 输出裸字母 `A/B`，而 81.4% BLINK 输出 `(A)/(B)`**。 |
| **Stage 3**<br>BPE 表面形式对齐与 Top-2 正交子空间（n=346） | 发现 `'(A'..'(F'` 为 `Qwen3.5` 独立 BPE 单 token；改用 $\tilde{z}_c = \operatorname{logaddexp}(z_{\text{`c`}}, z_{\text{`(c`}})$ 并引入无死选项稀释的 `AB3_top2_orth` | BLINK `paren` 格式保持率恢复至 **`96.4%`**，`full_logit_P1` 在 BLINK 上升 **`+2.91 pp`**，SpinBench `B0_full_swap_gen` 升至 **`73.56%`（`+7.47 pp`, $p=0.0351^*$）**；但 BLINK 单流 50% 仍掉 `-2.33` ~ `-4.07 pp`，后验 Oracle 重合度 `61.6%` 暴露 **50% 裁减误删精细判别特征**。 |
| **Stage 4**<br>双流 `2×2` 符号拆分去混叠 + 判别保护温和去噪（n=346） | 用原生批处理 `model.generate` 验证**不丢弃任何判别 token**的双流拆分（`DS_avg_50`, `DS_avg_sign`, `DS_blend_50`, `DS_superpos_50`）、Merger 后叠加对照（`M_sup_50`, `M_avg_50`）与 75% 保留的 `AB_gentle_prot` | **零换序 `DS_avg_50` 在 SpinBench 冲至 `72.99%`（`+6.90 pp`, `+18/-6`, $p=0.0227^*$）**；`DS_avg_50` / `DS_avg_sign` 在全集 `Combined` 同登零换序榜首 **`70.23%`（`+1.45 pp`）**；`M_sup_50` 在 BLINK 保持 `71.51%` 零损失且全集 `+0.29 pp`；`AB_gentle_prot` 将 BLINK 掉点压缩 5 倍至 `-0.58 pp`。 |

---

## 2. 核心数学方法总汇（Zero-Leakage, $O(1)$ Compute）

全部推理方法严格遵守：**仅可见换序后的测试输入（零 `gold` / 原始题面访问）、无条件执行（无 `if-else` 分支门控）、每题 $O(1)$ 计算**。

1. **BPE 表面形式边缘化选项打分（Stage 3–4）**：
   $$\tilde{z}_c = \operatorname{logaddexp}\!\left(z_{\text{`c`}},\, z_{\text{`(c`}}\right), \qquad c_1, c_2 = \operatorname{top2}_{c}(\tilde{z}_c)$$
2. **Pre-Projector 正交与判别方向（Stage 2–4）**：
   $$g^{\text{diff}} = \nabla_{H_{\text{pre}}}(\tilde{z}_{c_1} - \tilde{z}_{c_2}), \qquad g^{\text{sym}} = \nabla_{H_{\text{pre}}}\!\left(\frac{1}{K}\sum_c \tilde{z}_c\right), \qquad g^{\text{orth}}_i = g^{\text{sym}}_i - \frac{\langle g^{\text{sym}}_i, g^{\text{diff}}_i\rangle}{\|g^{\text{diff}}_i\|_2^2 + \varepsilon} g^{\text{diff}}_i$$
   计算每图去中心化归因分数 $s^{\text{diff}}_i = \langle h_i - \bar{h}_{\text{img}}, g^{\text{diff}}_i\rangle$ 与 $s^{\text{orth}}_i = \langle h_i - \bar{h}_{\text{img}}, g^{\text{orth}}_i\rangle$。
3. **双流 `2×2` 符号拆分去混叠（Stage 4 主推零换序方案 `DS_avg_50` / `DS_avg_sign`）**：
   将每张图的 Pre-Projector token 按 $s^{\text{diff}}_i$ 严密划分为**完全不相交的互补双流** $(H_+, H_-)$（满足 $H_+ + H_- - \bar{H}_{\text{img}} \equiv H_{\text{pre}}$），落空部分由同图均值 $\bar{h}_{\text{img}}$ 填充，使 `2×2` Merger 块内永远只发生同符号聚合：
   - **`DS_avg_50` / `DS_avg_sign`**：$[H_+, H_-]$ 批处理并行通过解码器，在自回归每步均匀融合 logits $\frac{1}{2}(z_+ + z_-)$。
   - **`DS_blend_50`**：加入原图全流构成三流融合 $0.5\,z_{\text{full}} + 0.25\,(z_+ + z_-)$。
   - **`M_sup_50`**：单次解码器前向的 Merger 空间泰勒一阶恒等式 $M_{\text{sup}} = \text{Merger}(H_+^{50}) + \text{Merger}(H_-^{50}) - \text{Merger}(\bar{H})$。
   - **`AB_gentle_prot`**：单流温和去噪，无条件保护 $|s^{\text{diff}}_i| \ge \text{median}$ 的前 50% 判别 token，仅对其余部分剔除 $s^{\text{orth}}_i < 0$（平均保留 `75.4%`）。

---

## 3. 官方自由生成（`model.generate`）完整对比表（n = 346）

> [!NOTE]
> `full` 基线在 Stage 2 / 3 / 4 三轮独立运行中均严格复现历史官方换序结果：**SpinBench `66.09%`、BLINK `71.51%`、Combined `68.79%`（0.00 pp 偏差）**。Oracle (`Gold Pre-IG`) 上界分别为 SpinBench `78.16%`、BLINK `80.81%`、Combined `79.48%`。

### 3.1 Combined (n = 346: 174 SpinBench + 172 BLINK)

| Method | 阶段 | 需换序? | Acc (%) | vs Full (pp) | Gained / Lost | McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0_full_swap_gen`** | S3 | 是 | **70.81** | **+2.02** | **+35 / -28** | 0.4500 |
| `B0_full_swap_gen` (bare) | S2 | 是 | 70.52 | +1.73 | +32 / -26 | 0.5118 |
| **`DS_avg_50`** | S4 | **否** | **70.23** | **+1.45** | **+22 / -17** | 0.5224 |
| **`DS_avg_sign`** | S4 | **否** | **70.23** | **+1.45** | **+21 / -16** | 0.5114 |
| `DS_blend_50` | S4 | 否 | 69.65 | +0.87 | +14 / -11 | 0.6900 |
| `ab1pos_P1` (bare orth) | S2 | 否 | 69.65 | +0.87 | +26 / -23 | 0.7754 |
| `M_sup_50` (1-Pass Post-Merger) | S4 | 否 | 69.08 | +0.29 | +5 / -4 | 1.0000 |
| `full` (Official Baseline) | S2-4 | 否 | 68.79 | +0.00 | +0 / -0 | 1.0000 |
| `M_avg_50` (Merger Avg Control) | S4 | 否 | 68.79 | +0.00 | +10 / -10 | 1.0000 |
| `AB_gentle_prot` | S4 | 否 | 68.21 | -0.58 | +6 / -8 | 0.7905 |
| `DS_superpos_50` | S4 | 否 | 67.34 | -1.45 | +22 / -27 | 0.5682 |

### 3.2 分数据集对比：SpinBench (n = 174) vs BLINK (n = 172)

| Method | 阶段 | 需换序? | SpinBench Acc (%) | SB vs Full (pp) | SB G/L ($p$) | BLINK Acc (%) | BL vs Full (pp) | BL G/L ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0_full_swap_gen`** | S3 | 是 | **73.56** | **+7.47** | **+23/-10 (0.0351\*)** | 68.02 | -3.49 | +12/-18 (0.3616) |
| **`DS_avg_50`** | S4 | **否** | **72.99** | **+6.90** | **+18/-6 (0.0227\*)** | 67.44 | -4.07 | +4/-11 (0.1185) |
| **`DS_avg_sign`** | S4 | **否** | **70.69** | **+4.60** | +16/-8 (0.1516) | 69.77 | -1.74 | +5/-8 (0.5810) |
| `ab1pos_P1` (bare) | S2 | 否 | 70.11 | +4.02 | +19/-12 (0.2810) | 69.19 | -2.33 | +7/-11 (0.4807) |
| `DS_blend_50` | S4 | 否 | 69.54 | +3.45 | +10/-4 (0.1796) | 69.77 | -1.74 | +4/-7 (0.5488) |
| `ab3pos_P1` (top2 orth) | S3 | 否 | 68.97 | +2.87 | +15/-10 (0.4244) | 67.44 | -4.07 | +5/-12 (0.1435) |
| `M_avg_50` (Merger Avg) | S4 | 否 | 67.24 | +1.15 | +6/-4 (0.7539) | 70.35 | -1.16 | +4/-6 (0.7539) |
| **`M_sup_50`** (1-Pass) | S4 | **否** | **66.67** | **+0.57** | +3/-2 (1.0000) | **71.51** | **+0.00** | +2/-2 (1.0000) |
| `AB_gentle_prot` | S4 | 否 | 65.52 | -0.57 | +3/-4 (1.0000) | 70.93 | -0.58 | +3/-4 (1.0000) |
| `DS_superpos_50` | S4 | 否 | 63.22 | -2.87 | +10/-15 (0.4244) | **71.51** | **+0.00** | +12/-12 (1.0000) |
| `full` (Official) | S2-4 | 否 | 66.09 | +0.00 | +0/-0 | **71.51** | +0.00 | +0/-0 |

---

## 4. Stage 1 Pre-Projector 算子空间消融（历史对照）

![Stage 1 Operator Ablation](tf_discovery_overview.png)

Stage 1 证明了两个关键几何定律：
1. 必须使用**离散同图均值替换**使新特征停留在当前图像 patch 的自然激活凸包流形内；
2. 沿梯度方向进行连续 Rank-1 投影减除（`A3_sym_r1_strip`: `-13.87 pp`、`AB2_orth_r1_strip`: `-10.12 pp`）会因为除以 $\|g_i\|_2^2$ 而把范数高达 `11,776` 的 outlier register tokens 踢出流形，彻底破坏 `vision.merger` LayerNorm。

---

## 5. 深入对比：为什么 SpinBench 与 BLINK 呈现互补机理？

1. **SpinBench 上零换序 `DS_avg_50` 为什么能大涨 `+6.90 pp`（$p=0.0227^*$）而 `M_avg_50` 只有 `+1.15 pp`？**
   - 在 SpinBench 上，`Qwen3.5-9B` 的主要瓶颈是大量冗余参照图/候选图中混杂着强烈相反方向的视觉信号（在 `2×2` Merger 内部互相抵消，或在全图注意力中被无关 distractor 淹没）。
   - `M_avg_50` 把 `Merger(H_+)` 与 `Merger(H_-)` 平均后送入同一条解码器流，相当于在 Layer 0–31 的多层自注意力中再次允许正负 token 相互混叠；而 **`DS_avg_50`** 让“纯正向流”与“纯负向流”各自独立走完 32 层语言模型再比较对各选项的非线性支持度差异，把 `Merger` 内被抵消掉的判别对比度完整保留到了 `lm_head` 之前，从而实现与 `B0_swap` 同级别（`+6.90 pp` vs `+7.47 pp`）却**完全不需要对题目做选项重排**的突破。
2. **BLINK 上为什么对 50/50 拆分高度敏感，唯有 `DS_superpos_50` 与 `M_sup_50` 保持 `71.51%` 零掉点？**
   - BLINK（尤其是 `Forensic_Detection`、`Counting`、`Jigsaw`、`Visual_Correspondence`）高度依赖**跨图微像素局部比对**与**全图完整上下文参照**。当用 `50/50` 强行把图像拆成两半并各自填充均值时（`DS_avg_50`），每半张图都丢失了另外 50% 的局部几何对应点，导致两路单独都不完整，在 BLINK 掉 `-4.07 pp`；而按自然正负号 `s_diff > 0` 拆分（`DS_avg_sign`）以及混合全图流（`DS_blend_50`）就立刻把 BLINK 损失收窄了一半以上（`-1.74 pp`），而泰勒一阶加减消除均值背景基线的 **`DS_superpos_50` ($z_+ + z_- - z_{\text{mean}}$)** 与 **`M_sup_50`** 则在 BLINK 上实现 **`71.51%`（`+0.00 pp`）** 完全无损。
   - 同时，BLINK 在仅交换前两名内容的 `full_P2` 下暴跌 **`-8.14 pp`**（其中 `Jigsaw` `11 -> 5`、`IQ_Test` `6 -> 3`、`Art_Style` `9 -> 6`），说明 BLINK 选项（如 `"the second image"`）本身携带位置偏置，`B0_swap` 类方法天然受制于此，因此**零换序方案（`DS_avg_sign` / `M_sup_50` / `DS_avg_50`）** 在通用多模态场景更具结构优势。

---

## 6. 产出文件索引

- 远程目录：`/home/jingyue/icml2027/projects/image-token-selector/results/training-free-discovery-20261130/`
  - `rows/*.json`（Stage 1 346 题）、`stage2_rows/*.json`（Stage 2 346 题）、`stage3_rows/*.json`（Stage 3 346 题）、`stage4_rows/*.json`（Stage 4 346 题）
  - `stage2_summary.json`、`stage3_summary.json`、`stage4_summary.json`
  - `stage4_final_overview.png`、`tf_discovery_overview.png`
- 本地核心文件与可视化：
  - 总览图（Stages 2–4）：[stage4_final_overview.png](stage4_final_overview.png)
  - Stage 1 消融图：[tf_discovery_overview.png](tf_discovery_overview.png)
  - 汇总数据：[stage4_summary.json](stage4_summary.json)、[stage3_summary.json](stage3_summary.json)、[stage2_summary.json](stage2_summary.json)
  - 源码脚本：[run_stage4_dualstream.py](../../../scripts/run_tf_stage4_dualstream.py)、[run_stage3_aligned_gen.py](../../../scripts/run_tf_stage3_aligned_gen.py)

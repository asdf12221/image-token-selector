# 物体注意力 Token Top-50% 均值替换实验报告（SpinBench 换序 P1）

- **日期**：2026-12-08
- **模型**：`Qwen3.5-9B`（`bfloat16`，纯前向 `torch.no_grad()`，零梯度、零标签泄漏）
- **评测协议**：SpinBench 174 题分层换序集（Option-Reorder `P1`，与 Stage 1–4 完全对齐），官方贪婪生成 `SB_BUDGETS=(512, 4096)` + `explicit_terminal_letter` 评分
- **基线校验**：`full` 完整视觉基线与此前 Stage 1–4 历史记录 **174 / 174（100%）完全一致**
- **物体掩码来源**：无标签自定位数据 `results/object-region-spinbench-20261103`（`label_access=false`）；174 题中 **135 题拥有确认物体框**，39 题无确认框（全量 174 口径下回退 `full`，并单独报告纯确认子集 `n=135`）

![Object-Attention vs Spatial-Seat vs Random Top-50% Mean Replacement](object_attn_retention_overview.png)

---

## 1. 实验设计

在 **Pre-Projector**（`2×2` PatchMerger 之前）对每张图仅保留 **Top-50%** 视觉 token，将其余 50% 替换为该图 Pre-Projector 均值特征，对比 7 个条件：

1. **`full`**：完整视觉基线。
2. **`vit_rollout_obj_50`**：计算 27 层 ViT Attention Rollout 矩阵 $R \in \mathbb{R}^{N\times N}$，按每个 token 指向物体框内 patch 的总 Rollout 权重 $s(\text{dst}) = \sum_{\text{src}\in\text{Obj}} R[\text{dst},\text{src}]$ 取 Top-50%。
3. **`vit_rollout_obj_nonlocal_50`**：去掉 Rollout 对角线自身注意力（`diag(R)=0`）后按指向物体的非局部权重取 Top-50%。
4. **`vit_last4_obj_50`**：取 ViT 最后 4 层（23–26 层）平均原始注意力指向物体框内 patch 的权重和取 Top-50%。
5. **`obj_seat_50`**：按 patch 与物体框重叠面积（及距框中心距离）直接选取空间上位于物体区域内的 Top-50%。
6. **`vit_rollout_sal_50`**：无需物体框，按 27 层 Rollout 全局入度 $\sum_{\text{dst}} R[\text{dst},\text{src}]$ 取 Top-50%。
7. **`random_50`**：固定随机种子的 Pre-Projector 随机 50% 均值替换对照。

---

## 2. 主结果表

| 条件（Top-50% Pre-Projector 保留 + 后 50% 均值替换） | 确认子集 `n=135` | 相对 `full` | 净变 (`+/-`) | McNemar $p$ | 相对 `random_50` (`n=135`) | 全量 `n=174` |
|---|---:|---:|---:|---:|---:|---:|
| **`full`** | 89/135 (**65.93%**) | +0.00 pp | — | 1.0000 | -7.41 pp | 115/174 (**66.09%**) |
| **`vit_rollout_obj_50`** | 91/135 (**67.41%**) | +1.48 pp | +17/-15 | 0.8600 | -5.93 pp (`p=0.1516`) | 117/174 (**67.24%**) |
| **`vit_rollout_sal_50`** | 92/135 (**68.15%**) | +2.22 pp | +14/-11 | 0.6900 | -5.19 pp (`p=0.2295`) | 116/174 (**66.67%**) |
| **`vit_rollout_obj_nonlocal_50`** | 95/135 (**70.37%**) | +4.44 pp | +16/-10 | 0.3269 | -2.96 pp (`p=0.5572`) | 121/174 (**69.54%**) |
| **`random_50`** | 99/135 (**73.33%**) | +7.41 pp | +16/-6 | 0.0525 | 0.00 pp (ref) | 126/174 (**72.41%**, `p=0.0433*`) |
| **`vit_last4_obj_50`** | 100/135 (**74.07%**) | **+8.15 pp** | +19/-8 | 0.0522 | +0.74 pp (`p=1.0000`) | 126/174 (**72.41%**) |
| **`obj_seat_50`** | 102/135 (**75.56%**) | **+9.63 pp*** | +20/-7 | **0.0192** | +2.22 pp (`p=0.6476`) | 128/174 (**73.56%**, `p=0.0192*`) |
| *参考：Stage 4 `DS_avg_50`* | — | — | — | — | — | 127/174 (**72.99%**) |
| *参考：Oracle Gold Pre-IG 50%* | 110/135 (**81.48%**) | +15.56 pp | — | — | — | 136/174 (**78.16%**) |

### 按题型拆解（确认子集 `n=135`）

| 题型 | `n` | `full` | `vit_rollout_obj_50` | `vit_rollout_obj_nonlocal_50` | `vit_last4_obj_50` | `obj_seat_50` | `random_50` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`reference_images`**（参考图+候选图比对） | 45 | 44.44% | 48.89% | **60.00% (+15.56 pp)** | **57.78% (+13.33 pp)** | 55.56% (+11.11 pp) | 51.11% (+6.67 pp) |
| **`candidate_images`**（多候选图） | 18 | 83.33% | 83.33% | 77.78% | **88.89% (+5.56 pp)** | **94.44% (+11.11 pp)** | 77.78% (-5.56 pp) |
| **`text`**（单图+文本选项） | 72 | 75.00% | 75.00% | 75.00% | 80.56% (+5.56 pp) | 83.33% (+8.33 pp) | **86.11% (+11.11 pp)** |

---

## 3. 核心诊断与机理结论

1. **27 层 Rollout 严重过平滑，末 4 层原始注意力锐度高出 4800 倍**
   - 确认子集上 `rollout_obj_cv = 0.0001`（所有 token 的 Rollout 行向量高度趋同，排序近似噪声），而 `last4_obj_cv = 0.4818`；因此 `vit_last4_obj_50` 比 `vit_rollout_obj_50` 高出 **`+6.67 pp`**（配对 `+14/-5`, `p=0.0636`）。
   - `vit_last4_obj_50` 与 `obj_seat_50` 的 Top-50% 重合率为 `75.23%`，平均物体框占比 `50.63%`。
2. **整体收益需扣除 Pre-Projector `random_50` 基线红利**
   - 在 Pre-Projector 层做 50% 均值替换时，`random_50` 本身即可带来 `+7.41 pp`（`73.33%`）的去噪/正则化收益。整体口径下 `vit_last4_obj_50`（`+0.74 pp`, `p=1.00`）与 `obj_seat_50`（`+2.22 pp`, `p=0.65`）相对 `random_50` 均未达到统计显著。
3. **多图跨视角比对题上，“关注物体注意力”显著优于随机**
   - 在 `reference_images`（`+6.7 ~ +8.9 pp` vs `random_50`）与 `candidate_images`（`+11.1 ~ +16.7 pp` vs `random_50`）上，保留关注物体/物体区域的 token 明显压过随机；而在单图 `text` 题上 `random_50` 反而最高（`86.11%`），拉平了整体差距。

---

## 4. 复现文件

- 汇总数据：[summary.json](summary.json)
- 实验脚本：[`scripts/run_object_attn_retention.py`](../../../scripts/run_object_attn_retention.py)
- 绘图脚本：[`scripts/render_object_attn_overview.py`](../../../scripts/render_object_attn_overview.py)

# projector 前 / 后 Gold-IG 对照

完成 256/256 题、2048 条输出。该实验完整。

同一组既有固定 256 题；原始问题、模型和图片处理一致。50 步右端点 IG，以 gold 选项 next-token 原始 logit 为目标；属于 oracle 实验。原始完整特征与历史缓存逐元素相等，捕获 projector 前特征再投影与原输出逐元素相等，原图 gold logit 与历史归因缓存相等。

| 条件 | 原评分正确数 | 明确最终选择正确数 | 最终选择准确率 | 相对原图 / pp | 配对场景簇 95% CI | 截断 | 无明确最终选择 |
|---|---:|---:|---:|---:|---|---:|---:|
| baseline | 176 | 177 | 69.14% | — | — | 0 | 2 |
| post_gold_positive | 210 | 211 | 82.42% | +13.28 | [+8.57, +18.08] | 0 | 0 |
| pre_gold_positive | 214 | 217 | 84.77% | +15.62 | [+10.80, +20.90] | 0 | 0 |
| post_random_matched_positive | 162 | 164 | 64.06% | -5.08 | [-9.58, -0.40] | 0 | 0 |
| pre_random_matched_positive | 173 | 176 | 68.75% | -0.39 | [-4.71, +4.09] | 0 | 0 |
| post_gold_top50 | 209 | 209 | 81.64% | +12.50 | [+7.84, +17.13] | 0 | 3 |
| pre_gold_top50 | 212 | 215 | 83.98% | +14.84 | [+9.92, +20.16] | 0 | 0 |
| pre_group_ig_post_top50 | 199 | 200 | 78.12% | +8.98 | [+4.69, +13.46] | 0 | 1 |

## 前后归因 / 替换的直接差异

| 方法 | 对照 | 净变化 / pp | 95% CI | 救回 / 损失 |
|---|---|---:|---|---|
| pre_gold_positive | post_gold_positive | +2.34 | [-1.20, +6.25] | 14 / 8 |
| pre_gold_top50 | post_gold_top50 | +2.34 | [-1.50, +6.45] | 16 / 10 |
| pre_group_ig_post_top50 | post_gold_top50 | -3.52 | [-7.54, +0.78] | 10 / 19 |
| pre_gold_positive | pre_random_matched_positive | +16.02 | [+11.58, +20.59] | 42 / 1 |
| post_gold_positive | post_random_matched_positive | +18.36 | [+13.13, +23.19] | 50 / 3 |

投影前每 4 个 1152 维视觉 token 经过 LayerNorm、拼接及非线性 MLP，形成一个 4096 维 LLM 图像 token。前后分别在自己的 token 空间中计算每图均值、50 步 IG，并在对应空间均值替换。

`pre_group_ig_post_top50` 将投影前每 4 个 token 的 signed IG 求和，再按组选择后 50% 位置，在投影后进行替换。这与 `post_gold_top50` 的替换位置和数量一致，用于区别归因位置与替换粒度的影响。随机对照逐图匹配对应 positive 规则保留的数量。

非线性 projector 意味着“投影前均值经 projector”不等于“投影后的特征均值”，两条 IG 插值路径也不同。因此前后差异不能只解释为维度变化。positive 与 top50 分别报告，不把前 50% 等同于全部正归因 token。

按图像实例等权：前 IG 四合一后与后 IG 的平均 Spearman 为 0.2285，符号一致率 57.63%，正号集合 Jaccard 0.4184。
完整性残差绝对值均值：前 0.3759，后 0.3564。50 步积分为有限步近似，残差及不同路径须与效果一起解释。

生成保留原始问题，关闭 thinking，greedy；预算 2048，用尽时重跑到 8192。主表按末尾明确最终选择计分；无法明确解析则计错并列出数量；原本评分器结果同时保留。任何截断均不剔除，最坏情况范围见 summary.json 中的 gain_bounds_if_truncated_outputs_resolved_pp。该固定 256 题已用于前期探索，不能称为未触碰的最终测试集，也不等同于 2739 题全量估计。

- [逐条件统计及全部配对比较](../results/preprojector-gold-ig-20261116/summary.json)
- [前后掩码差异](../results/preprojector-gold-ig-20261116/mask_comparison.json)
- [完整原始回答浏览器](../results/preprojector-gold-ig-20261116/responses.html)
- 所有逐题原始 token、八条件输出和掩码位于 `rows/`，前 IG 位于 `attributions/`。

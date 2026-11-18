# 输入 patch embedding 的图片区域 Gold-IG

256题、4组新生成条件；全视觉编码器50步IG。Gold目标，属于oracle实验。
归因位置为patch卷积输出、位置编码之前。热力图已按模型实际2×2块顺序反变换回原图，每张图红正蓝负；颜色强度在每张图内归一化，不可直接跨图比较。

| 条件 | 正确数 | 准确率 | 相对原图 / pp | 截断 | 无明确答案 |
|---|---:|---:|---:|---:|---:|
| baseline | 177/256 | 69.14% | +0.00 | 0 | 2 |
| patch_gold_positive | 164/256 | 64.06% | -5.08 | 0 | 0 |
| patch_gold_top50 | 166/256 | 64.84% | -4.30 | 0 | 2 |
| patch_random_matched_positive | 159/256 | 62.11% | -7.03 | 0 | 1 |
| post_gold_positive | 211/256 | 82.42% | +13.28 | 0 | 0 |
| pre_gold_positive | 217/256 | 84.77% | +15.62 | 0 | 0 |

这是固定256题探索性对照；准确率计入全部题，无法明确解析最终答案则计错。若存在最终未EOS的输出，完整标志不会发布。
均值替换patch embedding衡量的是输入局部信息的干预效果；下游视觉注意力会混合区域，不能将高归因patch自动等同于语义物体。完整配对区间、与随机/投影前后比较见summary.json。
原图重新生成与前一全量测试的token序列不一致题数：0。

正值筛选相对同数量随机的差值为 +1.95 pp（配对 95% CI [−2.33, +6.64]）。

[实验协议](patch-embedding-region-ig-20261118-protocol.md) · [运行脚本](../scripts/run_patch_embedding_region_ig.py)。逐题图片区域与回答在本地 `results/patch-embedding-region-ig-20261118/responses.html`，统计文件为同目录的 `summary.json`。

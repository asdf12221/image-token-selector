# L14 CounterFlip 原图空间诊断

## 案例筛选

在 300 题选参集中，9 题同时被原图 L31 和 VCD 判错、被 CounterFlip 判对，6 题由原图判对变为 CounterFlip 判错。先分单图和多图，再在每一类取正确项对最强错误项 margin 变化最大的案例。

| 配对 | 救活 | 改错 |
| --- | --- | --- |
| 单图 | #1516，方位变换（后方） | #1490，方位变换（后方） |
| 多图 | #751，部分遮挡的旋转选图 | #2599，车辆心理旋转 |

图像按换序后的模型输入排列。选项标签与换序一致。救活题固定原图误选项为 foil，改错题固定 CounterFlip 误选项为 foil。两个层级始终用同一 foil。

## 1. 跨层末位 query 注意力

L11、L15、L23、L27、L31 的头均值以实际视觉 token 概率叠回原图，保留图像之间的注意力质量。差值为 L15 − L31。

![单图注意力对照](single-image-attention.png)

![多图注意力对照](multi-image-attention.png)

- #751 的正确选项 B 从 L15 的 1.32% 总注意力降至 L31 的 0.97%，而 VCD 误选的 C 从 1.18% 升至 1.48%。
- #1516 和 #1490 在两层的峰值都落在左上角。#1516 左上角质量几乎持平，#2599 的参考图左上角则由 0.34% 升至 0.75%。这些样本中的注意力迁移有多种形态。

## 2. L14 与 L31 的 pre-merger patch 归因

从每张图的均值基线到原图，对固定 Gold − Foil margin 分别取一步右端点 IG。每题的 L14、L31 使用同一色标。跨案例的显示限幅标在图左侧。

![单图一步 IG](single-image-attribution.png)

![多图一步 IG](multi-image-attribution.png)

一步积分的完备性残差较大，#2599 的 L31 残差约为 +170.61 logits。请把热图用于定位端点附近的局部梯度。完整的基线差、IG 和及残差见 [诊断数据](diagnostics.json)。

## 3. L14 与 L31 的空间 Logit Lens

对每个已合并视觉 token 的层输出施加 decoder RMSNorm，并用相同的 Gold − Foil lm_head 读出。图中显示的是视觉 token 上的选项边际。

![单图 Logit Lens](single-image-lens.png)

![多图 Logit Lens](multi-image-lens.png)

## 4. 真实 27 层 ViT rollout 与归因区域

从每层旋转后的 Q/K 重算实际 softmax 注意力。逐图复合残差 rollout，再对去列均值的矩阵做 SVD。青线是第一左奇异向量的中位数分区，黄线是 L14 正归因强区。分区面积各约 50%，正负号可以整体互换。

![单图 rollout 与归因叠加](single-image-rollout.png)

![多图 rollout 与归因叠加](multi-image-rollout.png)

#1516 的 L14 正 IG 约 87.6% 落在同一半区，#1490 约为 54.3%。多图中，#751 正确选项 B 约为 78.8%，但 #2599 被改错时原本正确的 A 也有约 85.3% 集中在一侧。这里的轮廓是 attention rollout 的谱分区，视觉物体边界需要独立标注验证。

## 复现

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/visualize_tf_counterflip_cases.py \
  --resources "$RESOURCE_ROOT" --discovery results/tf-broad-probes-300 \
  --output results/tf-counterflip-spatial-20261204
```

运行需要 300 题扫描的逐题 JSON。配对和展示规则固定在 [脚本](../../../scripts/visualize_tf_counterflip_cases.py) 中。

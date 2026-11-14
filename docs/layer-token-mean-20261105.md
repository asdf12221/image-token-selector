# 中间层视觉 token 均值保留试验

日期：2026-11-05。结果目录：[layer-token-mean-spinbench-20261105](../results/layer-token-mean-spinbench-20261105/)。

## 与 projector 实验对齐的定义

沿用 Qwen3.5-9B、SpinBench、非思考贪心生成、128-token 预算和原评分。原图 projector / merger 输出的 50 步 signed Gold-IG 排名保持固定，不在中间层重新计算 IG。每图保留前 10%、25%、50%、75%、90%，未保留位置替换为**该层同一张图全部原始视觉 hidden token 的 FP32 均值，转回 BF16**。

操作对象是 decoder block 完成 attention、MLP 和残差后的 hidden token 向量，未修改 V 投影。选中视觉向量及文本在 hook 处精确保持；每次只操作一个 block，不将九层替换叠加。均值由该次未替换的 block 输出计算，不使用 projector 均值，也不只对保留部分求均值。

测试层编号从 0 起：0、3、7、11、15、19、23、27、31。跨层使用原图 token 到完整序列位置的同一映射。缓存和后续解码采用原生流程：目标 block 的自身缓存已经在输出 hook 之前写入，替换后的视觉向量影响其后续 block；decode 新文本不进行均值替换。它测量的是这个明确干预边界，不声称清除早层已传播到文本或缓存的信息。

最后 block（31）之后只剩逐位置归一化与输出头，且该 block 的缓存已建立；只改视觉位置预计不影响输出答案。因此将其设为负对照，检查生成 token 和首步 gold logit 与基线精确一致。

## 探索规模与对照

按任务分层，固定哈希排序每任务取两题，不使用标签或历史正确性挑题：53 个任务、106 题。它是探索子集，不代表全量准确率。

每题包含 101 个条件：1 个完整视觉基线；projector 与 9 个中间层位置，各比较 5 档比例、Gold 与随机两种选区。随机保留同图同数量，固定种子 20261105，五档为同一排列的嵌套选区。projector 的 Gold 结果需要逐题复现已有实验对应预测。

正式子集开始前，在 row 0、238 上执行真实 GPU 门槛：原生和缓存特征基线、历史基线、九层 keep100 的逐 token 与首步 logit 恒等、projector Gold50 历史复现、各层 Gold50 生成及最后层负对照。均值、保留位置和文本保持由每次 hook 精确断言。

## 结果与执行入口

- [冻结配置](../results/layer-token-mean-spinbench-20261105/manifest.json)
- [运行状态](../results/layer-token-mean-spinbench-20261105/run_status.json)
- `smoke_validation.json`：通过 GPU 验证后生成。
- [动态比较表](../results/layer-token-mean-spinbench-20261105/comparison.md)
- `rows/<row_index>.json`：每题全部条件的生成、分数、掩码与替换审计。
- `workers/`：当前题目、层位、保留比例等进度。
- [执行脚本](../scripts/run_layer_token_mean.py)、[hidden token 替换实现](../evaluation/visual_layer_mean.py)。

控制器只使用 GPU 4–7 的空闲卡，先完成验证再派发四个有限分片；失败停止子进程，全部完成自动退出释放显存。对外报告应同时注明分母、探索性抽样和 Gold 标签参与选区。

之前 Gold 跨数据集实验已按用户要求停止，保留 MMVP 300、EmbSpatial 3074、BLINK 222 道完整题目；停止记录保存于该轮 `stop_record_20261105.json`。

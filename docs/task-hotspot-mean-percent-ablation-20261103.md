# 高频 token 按百分比均值消融（2026-11-03）

进度：2739/2739。

固定上次 Model-IG 前 10% 在发现图片中的入选频率排序，分别将频率排名前 10%、25%、50%、75% 的位置替换成同图原始 token 均值，每图取 floor(N×p/100)，四档各配同数随机替换，其余位置精确保持。

[实时结果与任务分组](../results/task-hotspot-mean-percent-spinbench-20261103/comparison.md)；[实验协议](../results/task-hotspot-mean-percent-spinbench-20261103/manifest.json)。

每题重跑完整视觉基线；保持历史生成与评分协议。全体和所有题内图片均留出的子集分别汇报。无训练支持的网格保持原始图像。

四个有限 GPU worker 完成后自动退出，释放显存；排队期间不加载模型。

# 高频视觉 token 的 V 值增强（2026-11-04）

进度：2739/2739。

复用上一组高频 token 均值替换的冻结选区和随机对照，按 10%、25%、50%、75% 选取，分别增强 V 值 2、3、4、8 倍。每题重跑 1 倍基线。

增强位置为 8 个 full_attention 层的 v_proj 输出，发生在完整提示 prefill 的注意力计算及缓存写入之前。原始视觉特征保持，decode 文本不增强。五题身份校验通过后自动放行全量。

[实时结果、均值消融和逐题 IG 增强参照](../results/task-hotspot-v-boost-spinbench-20261104/comparison.md)；[冻结协议](../results/task-hotspot-v-boost-spinbench-20261104/manifest.json)。

全量和所有题内图片均留出且有支持的 313 题分别报告；图像留出不保证场景或人物独立。无发现集支持的 3 个图像实例不增强。GPU 6、7 完成或出错后退出并释放显存。

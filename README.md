# Image Token Selector

主线实验：**一步 Pre-IG 选区 + 同图均值替换**。在原选项顺序下对正确答案的 logit 计算 projector 前的归因，每张图保留得分最高的一半 token，其余替换为该图的原始 token 均值。第二次推理先换序，再比较原图和均值替换；候选图片移动时，其视觉特征和掩码随图移动。

| SpinBench 全量（2,739 题，第二次推理换序） | 准确率 | 相比原图 |
|---|---:|---:|
| 原图 | 67.00% | — |
| **Pre-IG 均值替换** | **71.81%** | **+4.82 pp** |
| Pre-IG 均值替换 + V×2 | 71.01% | +4.02 pp |
| Pre-IG 真剪枝 | 67.14% | +0.15 pp |
| Post-IG 均值替换 | 66.34% | −0.66 pp |

Pre-IG 均值替换的换序增益，95% 配对区间为 **[+3.49, +6.13] pp**。同一实验设计还在 BLINK、CV-Bench 和 EmbSpatial-Bench 上测得正增益，详见[完整结果与判分口径](docs/reports/frozen-pre-ig-20261120/report.md)。

Gold-IG 在归因时使用正确答案，是 **oracle 实验**。换序检验的是固定掩码后收益是否依赖原来的选项位置。

## 复现 SpinBench

从仓库根目录运行。准备 `models/Qwen3.5-9B/` 和 `datasets/SpinBench/`；若资源存放在另一处，指定包含这两个目录的根路径。环境见[依赖记录](requirements/qwen-evaluation-runtime.txt)。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_spinbench_pre_ig_mean.py run \
  --resources /path/to/resources --output results/spinbench-pre-ig-mean
```

可在单独的输出目录加 `--limit 1` 做单题验证；`plan` 只生成计划，`report` 从已落盘的结果重算。这个入口从数据和模型权重开始计算，无需旧归因缓存。大体积预测、模型与数据按[结果目录约定](results/README.md)留在本地。

- [主线结果、对照和评测限制](docs/reports/frozen-pre-ig-20261120/report.md)
- [历史实验索引](docs/experiment-index.md)、[失败实验与评测问题](docs/negative-results.md)、[Gold-IG 步数与速度](docs/reports/pre-ig-speed-20261118/report.md)

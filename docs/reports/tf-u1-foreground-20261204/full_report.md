# SpinBench 全量复验 · 真实 ViT u1 背景干预

使用冻结的 `λ=0.5` 和 `γ=1.0`，沿用 [四案例与 300 题报告](report.md) 中的定号规则、左上角保留策略、换序和 eager attention 后端。判分使用候选字母的下一 token logits。全量共 2,739 题，复用了同设置的 300 题结果；补集是其余 2,439 题。逐题核对了唯一行号、有限 logits、分组完整性及复用记录的字节一致性。

| 样本 | 原图 | A 背景软收缩 | A 相对原图，pp（95% 配对 CI） | B 注意力偏置 | B 相对原图，pp（95% 配对 CI） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 300 题 | 69.67% | 69.67% | 0.00 [−2.67, +2.67] | 70.33% | +0.67 [−1.67, +3.00] |
| 2,739 题全量 | 67.54% | 67.03% | −0.51 [−1.72, +0.62] | 67.40% | −0.15 [−0.88, +0.55] |
| 2,439 题补集 | 67.28% | 66.71% | −0.57 [−1.89, +0.74] | 67.04% | −0.25 [−0.98, +0.49] |

全量中，A 将 126 题由错变对、140 题由对变错；B 分别为 48 和 52 题。四案例上观测到的顶部 IG 粗糙度下降或前景注意力占比上升，在这组固定参数下未形成总体准确率增益。

## 复现

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_tf_u1_foreground_pilot.py \
  --resources "$RESOURCE_ROOT" --discovery results/tf-broad-probes-300 \
  --scan full --output results/tf-u1-foreground-full-20261204/shard-0

python scripts/run_tf_u1_foreground_pilot.py \
  --resources "$RESOURCE_ROOT" --discovery results/tf-broad-probes-300 \
  --scan full --report-scan --output results/tf-u1-foreground-full-20261204
```

[全量汇总](full_summary.json) · [补集汇总](complement_summary.json) · [300 题汇总](discovery_summary.json)

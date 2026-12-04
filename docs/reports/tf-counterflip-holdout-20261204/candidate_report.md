# SpinBench CounterFlip 留出集 · 候选打分

上一轮用 300 题选定 L14、α=0.5、β=0.5。本次按原抽样清单严格排除这 300 题，在其余 2,439 题上复验。采用相同的选项换序和候选字母下一 token 判分。每题只运行一次原图前向和一次均值替换前向，六个条件共用 logits。

## 选参集核查

固定 α=β=0.5，L14 至 L18 的增益依次为 +4.67、+3.67、+2.00、+0.33、−1.33 个百分点。纯末层视觉对比在 α=0.5 时提升 +1.67 个百分点。在同一组题上，加入 L14 增量后相对纯末层视觉对比提升 +3.00 个百分点，95% 配对区间为 [0.00, 6.00]。

## 留出结果

| 方法 | 正确题数 | 准确率 | 相对原图（百分点） | 95% 配对区间（百分点） |
| --- | ---: | ---: | ---: | ---: |
| `full_L31` | 1636 | 67.08% | 0.00 | [0, 0] |
| `VCD_only` | 1640 | 67.24% | 0.16 | [-1.03, 1.35] |
| `DoLa_style` | 1616 | 66.26% | -0.82 | [-2.17, 0.49] |
| `MidAnchor_only` | 1647 | 67.53% | 0.45 | [-0.49, 1.39] |
| `CounterFlip` | 1655 | 67.86% | 0.78 | [-0.45, 1.93] |
| `CounterFlip_mean_L12_L16` | 1649 | 67.61% | 0.53 | [-0.57, 1.68] |

CounterFlip 相对 VCD_only 增益为 +0.62 个百分点（95% 配对区间 [−0.41, 1.60]，84 道由错转对、69 道由对转错）。相对 DoLa_style 增益为 +1.60 个百分点（[0.16, 3.04]）。相对 L12–L16 窗口均值增益为 +0.25 个百分点（[−0.49, 0.94]）。这组配对结果支持考察加回视觉增量的符号，L14 锚定在 VCD 上的独立增益仍有不确定性。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_tf_counterflip_holdout.py candidate \
  --resources "$RESOURCE_ROOT" \
  --discovery-manifest docs/reports/tf-broad-probes-20261204/manifest.json \
  --output results/tf-counterflip-holdout-20261204/candidate
```

[抽样及配置](candidate_manifest.json) · [完整汇总](candidate_summary.json)

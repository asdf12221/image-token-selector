# SpinBench CounterFlip 留出集 · 全词表自由生成

在排除 300 道选参题后的同一组 2,439 题上固定 L14、α=0.5、β=0.5。CounterFlip 在 Hugging Face `generate()` 内每步组合全词表 logits，原图和均值替换两路共享生成前缀并保留独立缓存。使用原始 SpinBench 提示词的同一换序协议、贪心生成、关闭 thinking，预算依次为 8,192、16,384、32,768，并用 `explicit_terminal_letter` 判分。历史 Pre-IG Oracle 已逐题对齐提示词、图像顺序和答案。新跑的原图基线和历史原图基线的生成文本在 2,439 题上全部一致。

| 方法 | 正确题数 | 准确率 | 相对原图（百分点） | 95% 配对区间（百分点） |
| --- | ---: | ---: | ---: | ---: |
| 原图 | 1,619 | 66.38% | 0.00 | — |
| CounterFlip | 1,448 | 59.37% | −7.01 | [−8.57, −5.45] |
| Pre-IG Oracle | 1,739 | 71.30% | +4.92 | [+3.40, +6.44] |

CounterFlip 相对同一留出集的 Pre-IG Oracle 下降 11.93 个百分点，95% 配对区间为 [−13.86, −10.13]。

## 生成诊断

- 原图未给出可解析的终止选项 28 题，CounterFlip 为 238 题。两路最终都以 EOS 结束，预算耗尽为 0 题。两路平均输出分别为 24.65 和 30.49 token。
- 有 185 题原图答对而 CounterFlip 未明确作答。两路都有明确答案的 2,199 题中，CounterFlip 为 65.85%，原图为 65.21%，差 +0.64 个百分点，95% 配对区间为 [−0.77, +2.00]。这是按生成结果筛出的诊断子集，正式结论采用全部 2,439 题。
- 逐题记录在生成时已经确定正确性。归档脚本修复了汇总统计对空终止选项的处理，使用同一批逐题记录重算；生成公式、缓存、预测及分母保持原实验协议。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_tf_counterflip_holdout.py generate \
  --resources "$RESOURCE_ROOT" \
  --discovery-manifest docs/reports/tf-broad-probes-20261204/manifest.json \
  --output results/tf-counterflip-holdout-20261204/generate
```

[抽样及配置](generation_manifest.json) · [完整汇总](generation_summary.json) · [候选打分对照](candidate_report.md)

# Gold IG 官方评分复核（2026-11-16）

直接执行作者官方评测类的原始方法，对保存的原始响应完成 2,739 题评分重放。四组结果均与此前逐题答案解析和评分完全一致，差异为 0。

| 条件 | 正确 / 2,739 | 官方准确率 | 相对完整视觉 |
|---|---:|---:|---:|
| 完整视觉 | 1799 | 65.68% | +0.00 个百分点 |
| Gold IG 前 50% | 2127 | 77.66% | +11.98 个百分点 |
| Gold IG 正值 token | 2138 | 78.06% | +12.38 个百分点 |
| 与正值等数量随机 token | 1740 | 63.53% | -2.15 个百分点 |

按官方评分口径，Gold IG 正值筛选多答对 339 题（救回 384 题，损失 45 题）。同数量随机选择下降，说明收益不能仅由减少 token 数量解释。

## 这里实际运行了什么

下载作者 main 分支的 `eval/vl_benchmark_evaluator.py`，并与本地保存版本比对：整个文件 AST 一致。执行完整原始 `VLBenchmarkEvaluator` 类，保留 `extract_answer`、`evaluate_single`、`evaluate_all` 及聚合方法，不复制或改写评分正则。跳过模型初始化与图片解码，推理接口按顺序返回此前保存的原始输出。原生评测输出写入四份 `*.official.jsonl`，第一行为官方 summary，随后为全部逐题记录。源码、输入摘要、日志与差异表均保留。

这属于官方评分重放，**没有用 lmdeploy/TurboMind 重新生成**。历史生成采用原始题目、贪心、128 token、Qwen3.5 非思考模式；特征干预通过 Transformers 完成。官方默认推理后端和本地特征干预后端不同，不能宣称整个官方推理流水线已经原样跑过。

## 如何解释收益

在官方指标下，使用正确答案构造的 Gold IG 掩码存在明显收益；这不等于已经实现无正确答案的选择器。官方解析器自身在没有答案标签时使用不区分大小写的首个独立字母，可能把英文冠词 a/A 当作 A。历史 120 道场景 mental rotation 的输出也存在截断，官方重评按原样保留，不能把这些分数当作全部输出的语义正确性验证。

本轮选项打乱实验使用新解释提示、更多 token 和逐题复核，属于另一个评测流程，不能替代这里的原协议结果。

## 复现与产物

- [官方重评统计](../results/gold-ig-official-score-audit-20261116/summary.json)
- [逐题差异表：四组均为 0](../results/gold-ig-official-score-audit-20261116/discrepancies.json)
- [完整视觉官方输出](../results/gold-ig-official-score-audit-20261116/full.official.jsonl)
- [Gold-positive 官方输出](../results/gold-ig-official-score-audit-20261116/gold_ig_positive.official.jsonl)
- [官方源码快照](../results/gold-ig-official-score-audit-20261116/sources/upstream_vl_benchmark_evaluator.py)

```bash
/home/jingyue/icml2027/.venv-vsibench/bin/python -m scripts.replay_spinbench_official_scoring
```

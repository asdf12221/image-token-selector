# SpinBench 无训练推理探针

2026-12-04 · Qwen3.5-9B BF16 · 单张 GPU · 选项换序后按候选字母的下一 token logit 判分

10 题冒烟测试通过。正式扫描用种子 42 按任务类型抽样，共 300 题、52 个任务类型。全层 Logit Lens 覆盖 32 层。当前 ViT 模块未暴露注意力权重，300 题均使用 pre-merger 谱亲和回退。

| 方法 | 准确率 | 相对基线（百分点） | 95% 配对区间（百分点） |
| --- | ---: | ---: | ---: |
| 原图 L31 基线 | 70.67% | 0.00 | — |
| L14 反翻转，α=0.5、β=0.5 | 75.33% | +4.67 | [+1.33, +8.00] |
| Pre-merger 范数最高 5% 的 token 替换为同图均值 | 71.00% | +0.33 | [−0.67, +1.33] |
| `u1` 视觉敏感度加权集成 | 70.67% | +0.00 | [−2.33, +2.33] |

L14 反翻转参数来自本次网格筛选，适合在独立样本上固定参数复验。区间按题配对 bootstrap 计算。

## 复现

从仓库根目录运行。将 `RESOURCE_ROOT` 设为包含 `models/` 和 `datasets/` 的目录，并选择一个可用 GPU。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_tf_broad_probes.py run \
  --resources "$RESOURCE_ROOT" --output results/tf-broad-probes-smoke --limit 10

CUDA_VISIBLE_DEVICES=0 python scripts/run_tf_broad_probes.py run \
  --resources "$RESOURCE_ROOT" --output results/tf-broad-probes-300 --n-samples 300 --seed 42
```

[完整汇总](summary.json) · [抽样清单](manifest.json) · [运行脚本](../../../scripts/run_tf_broad_probes.py)

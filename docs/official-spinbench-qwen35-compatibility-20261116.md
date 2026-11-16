# SpinBench 官方推理脚本与 Qwen3.5-9B 适配审计（2026-11-16）

官方脚本存在具体的后端控制和评测协议问题，不能认为“官方脚本原样运行”就自动适配 Qwen3.5-9B。也没有证据表明当前 Gold IG 的收益全部来自这些问题：直接执行作者原始评分方法，4 组共 10,956 条输出的解析和评分与此前完全一致；排除截断严重的 120 道场景旋转题，Gold-positive 仍比完整视觉多答对 339 题。

本次完成的是源码审计、CPU 构造流程测试、本地真实 processor 模板测试、全部题目的图片路径与顺序检查，以及官方评分重放。**未安装或启动 lmdeploy，未执行其 GPU 推理，也未证明不同引擎的逐题预测一致。**

## 已确认的问题

### 1. 指定 PyTorch 单卡时，后端配置被丢弃

[作者初始化逻辑](../third_party/SpinBench/eval/vl_benchmark_evaluator.py)中，`backend='pytorch'` 只有在 `tp > 1` 时传入 `PytorchEngineConfig`；`tp=1` 分支直接调用 `pipeline(model_path)`。运行原始 `__init__` 的 mock 引擎构造测试确认了这一行为。此时后端由 LMDeploy 自动选择，脚本打印的 target backend 不能证明实际后端。

PyTorch 多卡初始化失败时，脚本也会回退到 TurboMind。需要显式控制后端并记录实际配置，不能仅依据传入的字符串。

### 2. 没有显式控制 thinking，生成协议可能变化

官方脚本只配置 `top_p=1.0, temperature=0.0, max_new_tokens=128`，没有传入 `enable_thinking=False`。对本地 Qwen3.5-9B 的真实 `AutoProcessor` 做 CPU 测试：

| 模板调用 | assistant 提示尾部 |
|---|---|
| 省略 enable_thinking | `<think>\n` |
| enable_thinking=False | `<think>\n\n</think>\n\n` |

我们的历史实验显式关闭 thinking。官方脚本缺少这个控制项，因此与历史实验的推理条件并不自动一致；在不同 LMDeploy 版本下，需检查实际模板与输出，而不能直接假定其最终模式。此处证明的是本地模型模板的差异，没有实测 LMDeploy 的最终提示。

### 3. 128 token 和部分题目的输出要求不匹配

全部 2,739 题中，恰有 120 道 `infinigen_mental_rotation` 没有 `Only answer...` 的单字母输出要求。历史完整视觉和 Gold-positive 在这 120 题全部达到 128 token 上限。官方脚本不会要求补完，也不区分“输出截断”和“给出了错误结论”，直接对当前文本解析计分。

### 4. 官方解析器会把英文冠词 a/A 当成选项 A

原始 `extract_answer` 优先找 `<answer>...</answer>`，没有标签时使用不区分大小写的独立字母匹配，返回第一个匹配。例如：

```text
输入：a rear view is visible
官方提取：A
```

这是直接执行作者方法得到的结果。完整视觉、Gold-positive 和 Gold IG top50 中分别有 80、91、94 题触发了小写字母兜底提取。这个数量不能直接解释为同等数量的评分错误，但说明官方解析不能充当语义正确性的验证。

### 5. 模型识别依赖目录名大小写

脚本用模型目录最后一段是否包含 `Qwen`、`InternVL` 或 `Molmo` 来决定是否保留图片占位符。CPU 输入构造测试确认，改成小写目录别名 `qwen3.5-9b` 会删除占位符，但仍传入全部图片。

当前实际模型目录名是 `Qwen3.5-9B`，**没有触发此问题**。对全部 2,739 题检查通过：4,441 张唯一图片均存在，替换后的图片占位符数量和图片列表顺序均匹配。该检查不包含 LMDeploy 内部的视觉预处理。

### 6. 原脚本没有 Gold IG 干预入口

它调用的是 `pipe((prompt, images), gen_config=...)`，没有我们使用的缓存视觉特征、mean replacement 或梯度计算接口。原样运行主要检验完整视觉推理；要评估相同 Gold IG 掩码，需要额外实现特征注入，并先验证“注入未经修改的完整特征”和常规图像路径的预测一致。

### 7. 分任务展示可能漏分类

`_parse_task_name` 识别 `rotation_imagination`，但未识别当前数据的 `mental_rotation`、`rotation_selection` 等名称，部分题型归入 unknown；展示使用的 task_order 也没有列出全部已识别类型。这个问题影响细分展示，原始 overall_accuracy 仍以全部 2,739 题为分母。

## 不能据此断言 LMDeploy 不支持 Qwen3.5

核对到的 LMDeploy 官方源码包含 `Qwen3_5VLModel`，识别 `Qwen3_5ForConditionalGeneration` 和 MoE 架构，并定义了多模态输入与视觉编码流程。因此，不能仅因 SpinBench 脚本较旧就认定 Qwen3.5 一定不受支持。

当前本地实验环境没有安装 lmdeploy。其版本支持、实际加载、默认后端、模板、图像分辨率与特征布局仍需真实引擎 smoke test 验证。来源快照中固定版本成功取得的 qwen3_5.py 和支持表标记为 verified；其他请求超时，不应把未验证的文件称作该版本的完整快照。

## 对 Gold IG 收益的影响

| 条件 | 全部 2,739 题：官方评分 | 排除上述 120 题：正确 / 2,619 |
|---|---:|---:|
| 完整视觉 | 1,799 / 2,739 = 65.68% | 1,778 |
| Gold IG 正值 token | 2,138 / 2,739 = 78.06% | 2,117 |
| Gold IG 前 50% | 2,127 / 2,739 = 77.66% | 2,105 |
| 与正值等数量随机 token | 1,740 / 2,739 = 63.53% | — |

Gold-positive 在全量上净增 339 题，排除这 120 道后仍净增 339 题。已有结果支持“在当前 Transformers 推理、原始提示和官方评分规则下，oracle Gold IG 掩码有收益”。尚不能声称“已在官方 LMDeploy 推理引擎上复现同样收益”，也不能把 oracle 掩码当作无答案选择器。

后续如进行引擎复现，应锁定版本、显式记录有效后端与 thinking 模式、核对输入图像和网格、确认 full→full 特征注入一致性，再比较完整视觉和 Gold IG。输出预算与解析规则若调整，应作为单独修正版协议，同时保留官方原口径。

## 证据与复现

- [官方评分复核报告](gold-ig-official-scoring-20261116.md)及[统计](../results/gold-ig-official-score-audit-20261116/summary.json)。
- [推理适配测试结果](../results/gold-ig-official-score-audit-20261116/inference_audit.json)。引擎构造测试使用 mock，模板测试使用真实本地 processor。
- [作者脚本快照](../results/gold-ig-official-score-audit-20261116/sources/upstream_vl_benchmark_evaluator.py)：与项目原保存版本字节完全相同，SHA-256 为 `231166d3406519283a9ed210add54a75b173dbf1a399197e84eb46430ca3f2c2`。
- [LMDeploy 源码下载记录](../results/gold-ig-official-score-audit-20261116/sources/lmdeploy/manifest.json)：成功项包含 SHA，失败项明确保留请求错误。

```bash
/home/jingyue/icml2027/.venv-vsibench/bin/python -m scripts.replay_spinbench_official_scoring
/home/jingyue/icml2027/.venv-vsibench/bin/python -m scripts.audit_spinbench_official_inference
```

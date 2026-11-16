# 不知道正确答案时，直接选择正 Gold-IG token

日期：2026-11-16。模型：本地 Qwen3.5-9B；数据：SpinBench，2,739 题、7,037 个题内图像实例、641,204 个视觉 token。

本轮得到两个可实现的方法：**不需要训练的候选交集规则**，以及**需要训练标注、推理不需要正确答案的直接 token 分类器**。后者的正负识别准确率达到 85.30%，但实际筛选后的全量答题准确率为 65.75%，完整视觉为 65.68%，尚未复现 oracle 的收益。

![实验概览](../results/direct-token-selector-20261116/direct_token_overview.png)

## 1. 选出来的 token 有什么数学特点

这里的“正梯度”是有符号积分梯度为正，不是梯度范数大。对候选字母 c：

\[
A_{ic}=(x_i-\mu_j)^\top\frac1{50}\sum_{k=1}^{50}
\nabla_{x_i}z_c\bigl(\mu+\tfrac{k}{50}(X-\mu),Q\bigr).
\]

x 为视觉 merger 输出，μ 为每张图所有 token 的特征均值，目标 z 是候选字母的原始 next-token logit。均值和干预沿用历史 BF16 实现。以下所有保证都要求候选枚举完整、目标与基线定义一致。

### 可以确定为正的一部分

令未知正确候选为 y，则：

\[
P_{\rm core}=\{i:\min_c A_{ic}>0\}\subseteq\{i:A_{iy}>0\},
\qquad
N_{\rm core}=\{i:\max_c A_{ic}\le0\}\subseteq\{i:A_{iy}\le0\}.
\]

证明只需注意 y 是被枚举候选之一。**不需要先预测 y，也不需要任何训练标签。**

| 类别 | token 数 | 占全部 token |
|---|---:|---:|
| 所有候选下都为正 | 136,597 | 21.30% |
| 所有候选下都非正 | 128,689 | 20.07% |
| 候选间正负有分歧 | 375,918 | 58.63% |

正交集覆盖全部 Gold-positive token 的 **41.40%**，在本缓存中正号精确率为 100%。按图平均的正 IG 质量覆盖率为 37.96%。这里保证的是归因符号，不能推出“只留下它们会答得更好”。固定 256 题实验中，只保留交集的正确率从 68.75% 降到 57.42%，因为遗漏太多正 token。

### 同一种候选符号模式，必须具有相同标签

定义 S_i=(1[A_i1>0],…,1[A_iC>0])。同一道题中，如果 S_i=S_j，那么不论 y 是什么，都有 1[A_iy>0]=1[A_jy>0]。这个约束可以跨该题的多张图片使用；每题至多有 2^C 种模式。

因此正 token 集合有明确的候选结构。仅看 token 的范数或位置会丢掉这个结构。反过来，有分歧的 token 的符号随 y 变化，仅凭候选 IG 矩阵、又不增加有关 y 的信息，不能保证逐个恢复。

### 应该平均符号，还是平均 IG

若 p_c 是给定观测条件下正确候选的真实后验，则：

\[
q_i=P(A_{iy}>0\mid\mathrm{observations})=\sum_c p_c1[A_{ic}>0].
\]

等代价正负分类应选择 q_i>1/2。它与 1[Σ_c p_c A_ic>0] 不同：后者会受少数候选的大幅度 IG 影响。实际原模型 softmax 未必校准为正确性后验，不能把代入原模型概率后的 q 当作精确概率。

无需训练的可运行版本为：**对所有候选计算 IG，用原模型候选概率给正号投票加权，保留票数大于 0.5 的 token。**正负识别准确率为 81.46%，略高于直接使用模型最高概率候选的 81.10%。

## 2. 已实现的直接 token 选择器

更强的实现直接学习 q_i，不先选出一个答案再复制其整个掩码：

1. 原图前向一次，记录候选概率及回答位置全部 32 层的候选读出。
2. 对全部 2–4 个候选分别计算 50 步 IG，形成候选 × token 矩阵。
3. 所有候选同为正的 token 强制保留，同为非正的强制排除。
4. 对其余 token，用分类器预测正号分数，保留分数大于 0.5 的位置。

199 个输入特征包括：按原模型概率排序的候选 IG、图内排名、归一化幅度、候选正号投票、公共/差异成分，以及逐层候选读出与上述 IG 的组合。逐层读出使用最终 RMSNorm 和候选 lm_head 行，是未经校准的诊断分数。

训练标签是**训练题**的 Gold-positive 符号，推理接口没有正确答案参数。使用固定 HistGradientBoostingClassifier：150 轮、15 叶、63 bins、min_samples_leaf=200、L2=10、学习率 0.06，无 early stopping。仅训练有候选符号分歧的 token；每题等权，题内每图等权。没有使用题号、题型、正确性、gold 概率或答案字母身份作为特征。

按共享图片的传递连通分量隔离五折，共 1,213 组；同组所有题目和 token 都在同一折。没有把此前监督候选验证器的 OOF 概率堆叠进特征，避免其训练集包含外层测试组。

### 识别效果

以下为逐 token 正负准确率；AUC 先逐图计算，再对有效图像实例平均。“原模型答错题”指原图候选 argmax 错误的题。

| 方法 | 正负准确率 | 图内 AUC | 原模型答错题 AUC |
|---|---:|---:|---:|
| 模型最高概率候选的 IG | 81.10% | 0.830 | 0.593 |
| 原模型概率加权 IG | 81.38% | 0.862 | 0.720 |
| 原模型概率加权正号投票 | 81.46% | 0.906 | 0.783 |
| 直接 token 分类 | **85.30%** | **0.917** | **0.861** |
| 按绝对 Gold-IG 加权训练 | 83.87% | 0.907 | 0.851 |

直接分类在阈值 0.5 下精确率 85.65%、召回率 85.81%；找回原方法漏掉正 token 的 **49.13%**，排除原方法误选负 token 的 **49.10%**。纠正 59,519 个原错误，同时引入 32,602 个新错误。总体 token 保留率 51.56%；生成实验按题平均保留率 53.61%，两者加权方式不同。

按共享图片分组做 5,000 次 bootstrap，正负准确率相对模型候选 IG 提升 4.20 个百分点，95% 区间 [2.83, 6.80]。这描述本探索基准的分组采样不确定性，不能覆盖方法选择造成的偏差或证明外部泛化。

阈值掩码按图平均覆盖正 IG 质量从 83.60% 到 86.68%，暴露负 IG 质量从 16.73% 到 12.73%。若固定只保留前 50%，绝对 IG 加权模型覆盖正质量 87.55%、负质量暴露 10.44%，但它的实际答题结果更差，见下表。

### 后续激活到底有没有帮助

此前 token 自身的激活范数、几何量、白化、注意力和简单 Value 对齐没有得到稳定分离；正负组范数都随深度增长，末层负组还略大，详见[前一份机制报告](positive-gold-ig-mechanisms-20261116.md)。

本轮有效的层信号来自**回答位置对候选的读出与 token IG 的关系**。去掉所有层特征，仅用 35 个候选 IG/原始置信度特征，准确率仍为 84.42%、AUC 0.914；完整模型为 85.30%、0.917。层轨迹只贡献约 0.88 个百分点，主要信号来自候选 IG 的联合结构。

## 3. 真正筛选后答题，结果如何

原提示词、贪心生成、128 token 上限、BF16/SDPA。未保留位置用原图特征均值填充，保留序列长度与位置。这里没有推理加速结论。

### 全量主实验：2,739 题全部完成

| 条件 | 答对数 | 正确率 |
|---|---:|---:|
| 完整视觉 | 1,799 | 65.68% |
| 历史模型候选 IG 前 50% | 1,787 | 65.24% |
| 直接预测正 token，阈值 0.5 | 1,801 | **65.75%** |
| 已知答案的 Gold-positive oracle | 2,138 | 78.06% |

直接预测使 173 道原错题转对，同时让 171 道原对题转错，净增 2 题。提升 0.073 个百分点，图片连通组 bootstrap 95% 区间 **[-1.26, 1.40]**，没有可信的答题提升证据。

### 固定 256 题 pilot，包含失败结果

| 条件 | 答对数 / 256 |
|---|---:|
| 完整视觉 | 176 |
| 全候选正号交集 | 147 |
| 全候选正号并集 | 176 |
| 原概率正号投票 | 176 |
| 层读出概率正号投票 | 174 |
| 直接分类，阈值 0.5 | 177 |
| 直接分类，前 50% | 173 |
| 绝对 IG 加权分类，阈值 0.5 | 172 |
| 绝对 IG 加权分类，前 50% | 168 |
| 相同符号模式组内平均 | 176 |
| Hamming 解码后选该候选正 token | 178 |
| 历史模型 IG 前 50% | 179 |
| Gold-positive oracle | 210 |

同模式组内平均只把全量 token 识别准确率从 85.2973% 改为 85.3019%。把分数投影成候选掩码也做过：Hamming/BCE/simplex 候选选择分别答对 1,858/1,859/1,850 题，原候选 argmax 为 1,799。**候选选择提升不等于掩码后自由生成提升。**上述后处理没有使用测试标签，评价阶段才读取标签；pilot 微小优势未扩大为多轮全量试验。

为什么更像 Gold 掩码还没涨分？现在的证据只支持：符号误差下降还不足以复现干预收益。遗漏和误留的位置、幅度、候选相互作用都可能重要；完整路径上的 IG 可加性不保证子集掩码干预可加性，不能把这些可能性当作已经证实的原因。

## 4. 可调用接口与边界

实现：[evaluation/direct_ig_selector.py](../evaluation/direct_ig_selector.py)。输入全部来自原图和候选，API 不接收正确答案：

```python
from evaluation.direct_ig_selector import (
    certified_token_sets, DirectIGTokenSelector,
)

# candidate_ig[c]：每张图片一个长度 N 的 IG 数组。
# option_probabilities：原模型在全部候选上的归一化概率。
# layer_logits：32 × C，候选顺序与 letters 一致。
core = certified_token_sets(candidate_ig, letters)
selector = DirectIGTokenSelector(
    "results/direct-token-selector-20261116", setting="sign", fold=None,
)
selection = selector.select(
    candidate_ig, option_probabilities, layer_logits,
    letters=letters, threshold=0.5,
)
# selection[j]["kept_indices"] 为第 j 张图的选中位置。
```

fold=None 的五模型平均**只用于新的外部题目**。本 2,739 题应按 sign-training.json 的 question_folds 使用对应 held-out fold；在本数据上使用五模型平均会包含训练暴露。

计算成本为 C 次 50 步 IG，加一次收集层读出的原图前向；C 为 2–4。它是选择方法的原型，不是低成本部署方案。模型适配器、层数、目标字母、积分路径和均值处理都要与训练保持一致；更换模型需重新验证或训练。当前 API 接收已计算的 IG，模型采集沿用本项目既有流程。

**缓存限制：**本轮复用历史全候选缓存，按每个文件的 target_option 建立完整候选矩阵，不根据测试答案挑选候选。读取优先使用 gold 命名文件，同目标的独立 model 缓存存在 BF16/积分数值差异；前一轮审计最大 IG 差为 0.0630。因此“没有把答案作为输入”不等于已经排除所有缓存来源混杂。外部验证应对所有候选采用同一流程重新计算，并另行生成评价标签。本次数值结果属于探索性的缓存复用结果，不是无混杂外部验证。数学交集性质对同一定义的任意候选矩阵成立；与另一独立数值计算得到的 Gold 标签比较时，近零符号可能不同。

## 5. 审计、可视化与复现材料

![固定样例的 token 掩码](../results/direct-token-selector-20261116/token_selection_examples.png)

样例按固定哈希选取，分别来自原候选错误/正确的题，不按筛选改善挑图；只显示各题第一张图。绿色为选中，红色为误保留负 token，蓝色为漏掉正 token。图片用于解释掩码，不代表总体效果。

- [汇总](../results/direct-token-selector-20261116/summary.json)、[完整审计](../results/direct-token-selector-20261116/audit.json)：全部 641,204 个 held-out 分数与对应折模型重算逐位一致；图片组隔离、正负确定集、各生成掩码来源均通过检查。
- [训练脚本](../scripts/train_direct_token_selector.py)、[层特征消融](../scripts/train_direct_token_ablation.py)、[模式约束后处理](../scripts/decode_direct_token_masks.py)。结果目录保留十个折模型、OOF 分数、特征和题目 token 偏移。
- [全量生成结果](../results/direct-token-learned-full-20261116/summary.json)、[模式解码结果](../results/direct-token-pattern-decoding-20261116/summary.json)。全量包含 256 题历史 pilot 复用，复用文件 SHA 已核验，其余 2,483 题重新生成。
- 生成脚本随 pilot、full、pattern 三阶段演进；前两阶段确切源码保存在结果目录的 validate_pilot_source.py、validate_full_source.py，pattern 对应当前 [生成脚本](../scripts/validate_direct_token_selector.py)。各 manifest 保留运行源码 SHA，不应覆盖旧 manifest 绕过检查。

从仓库根目录执行 CPU 分析与审计：

```bash
/home/jingyue/icml2027/.venv-vsibench/bin/python -m scripts.train_direct_token_selector build
/home/jingyue/icml2027/.venv-vsibench/bin/python -m scripts.train_direct_token_selector sign
/home/jingyue/icml2027/.venv-vsibench/bin/python -m scripts.train_direct_token_selector mass_weighted
/home/jingyue/icml2027/.venv-vsibench/bin/python -m scripts.train_direct_token_selector summarize
/home/jingyue/icml2027/.venv-vsibench/bin/python -m scripts.analyze_direct_token_results
python3 scripts/plot_direct_token_results.py
```

这里依赖本机已存在的模型、SpinBench、候选 IG 和层读出缓存。重新采集实验时使用新输出目录及新 manifest，保留已有结果。

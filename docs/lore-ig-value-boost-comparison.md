# 与 LoRe 原文的区别：IG选区 cached-V 增强

论文：Look Before You Reason: Implicit Visual Thinking for Efficient Multimodal Reasoning，arXiv:2610.27341v1。核对第3.1/3.2/4.1节。

## 相同的核心操作

选中位置S，逐层执行 V'[j]=γV[j] (j∈S)，未选中V、K、位置与token顺序不变；只做一次更新。γ=2与论文默认值一致。没有修改图像或增加视觉token，保留其他视觉位置；不直接修改attention概率。增强不等于从视觉编码阶段恢复丢失细节。

## 有意改变的部分

|维度|LoRe|本次适配|
|---|---|---|
|选区来源|同一次生成输出box坐标后解析映射|复用已有50步signed IG排名，逐图取前10/25/50/75%，可分散|
|干预时刻|生成出可用box后，继续同一请求解码|原提示最后一个文本token前暂停，修改前缀cache后继续标准generate|
|训练|GRPO联合优化定位和回答；另有training-free对照|冻结Qwen3.5-9B，不进行训练|
|模型|Qwen2.5-VL-7B / Qwen3-VL-8B|Qwen3.5-9B混合架构|
|层范围|每个decoder层的选中V cache|仅有显式逐位置KV的8层full attention：0-based 3/7/11/15/19/23/27/31；24层linear attention状态不动|
|提示与评测|定位与回答格式；其基准与生成协议|原SpinBench提示，2739题，128-token贪心生成；沿用已有评分|
|标签|定位通常由图像和问题预测|Model-IG与随机不使用标签选区；Gold-IG使用正确答案，是oracle对照|

增强公式一致不意味着整个方法相同。此实验应命名为“LoRe-inspired IG-selected cached-V boosting”，不能称为LoRe完整复现。

论文在生成box后才修改缓存，该时点位于答案之前。当前无box提示：若等完整提示前向结束才改cache，首个输出的logits已经算完，答案直接输出字母时可能完全无法影响选择。因此保留最后一个原提示文本token未处理，在其处理前完成缓存修改；该时机是明确的适配，不是原文流程。

## 对照和验证

Model-IG、Gold-IG、同图同数量随机选区，四档比例；γ=1分段前向作为配对基线，γ=2干预。其他token保持原值，本轮不叠加均值替换，避免同时改变两种因素。

真实启动门槛：0、20、238、2619四题上，γ=1分段生成与标准完整prefill生成逐token完全一致，且标准输出与历史完整视觉输出一致。失败阻止全量第二worker启动。每次缓存修改精确检查选中V倍增、K/未选V/linear state不变；汇总独立检查选区、比例和评分。

该对照检验“按指定排名放大V能否改变回答”，不直接检验LoRe完整的定位学习机制。若日后复现LoRe，应另加同请求box生成/解析和定位后触发，采用兼容的全attention模型及论文评测配置。

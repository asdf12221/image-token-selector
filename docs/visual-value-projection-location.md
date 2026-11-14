# V增强的干预位置

采用 Qwen3.5 语言解码器 full attention 的 `v_proj` 输出，紧接 V=W_v h 之后，在 reshape、KV cache写入、attention加权求和之前增强选中的视觉位置。

```
原始视觉特征 → 语言解码器当前层隐藏状态
                    ├─ Q投影
                    ├─ K投影
                    └─ V投影 → [选中视觉位置 V *= 2] → KV写入/attention → 后续层
```

在标准完整prompt prefill执行；每个full-attention层只执行一次。decode阶段每步只投影新文本token，直接跳过，已有增强V在cache中保留，避免重复乘系数。

理由：在文本读取视觉内容之前完成干预，首个答案字母即可受影响；保留标准完整prefill及原始RoPE、cache流程；只直接改V分支，不把视觉输入整体缩放为Q/K/V联合干预。与LoRe原文“定位文本生成后修改现有cache”不同，本版本明确属于前向V增强适配。

层范围：0-based [3,7,11,15,19,23,27,31]，共8个full attention层。另24个线性attention层没有同类逐位置KV，不直接干预。本选择有明确的结构依据，但尚未证明是性能最优层；需要层消融才能作该判断。

边界说明：当前层未选中V输出不被hook直接修改，Q/K投影模块也未修改。但较早层的V干预会改变后续层隐藏状态，因此后续层Q/K、未选位置的激活及linear state可自然发生变化。不能声称它们相对完整未增强运行全局不变。

实验：冻结2739题原Model/Gold 50步signed IG排名，逐图取10/25/50/75%，外加同数量随机；γ=2，其他输入保持完整原值。γ=1与无hook标准生成的token和首步候选logits精确一致为真实四题门槛。已有真实attention模块CPU测试证明γ=1恒等、γ=2可影响末端query输出、decode文本跳过、异常移除hook；性能效果另由GPU评测判断。

此前split-prefill实验在模型加载阶段停止，完成0题，配置及日志保留在 `results/ig-selected-value-boost-20261103/`。新版本输出 `results/ig-selected-v-projection-20261103/`，不覆盖旧来源。

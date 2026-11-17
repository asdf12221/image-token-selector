# 输入 patch embedding 的图片区域 IG：待运行协议

按用户要求，等待当前 `full-preprojector-gold-ig-20261117` 全量推理与结构审计结束后，自动试验视觉输入 patch embedding 的区域归因。沿用既有固定256题探索集，不依据答题正确性或热力图选择样本。原有运行源码和结果不修改。

归因边界是 `model.model.visual.patch_embed` 的3D卷积输出，位于视觉位置编码相加之前，以及所有视觉Transformer块、projector之前。每个静态图patch对应处理后图像16×16空间像素；时间维采用模型原生的重复帧处理。目标仍为正确选项下一个token的原始logit，50步右端点IG。每图patch embedding的坐标均值为baseline，位置编码保持原样，梯度通过全部视觉块、projector与语言模型。该方法使用正确答案，属于oracle归因。

新增四组：原图、输入patch正IG、输入patch top50%、逐图匹配正IG数量的随机patch。选中位置保留原始embedding，其余以同图原始embedding均值替换，不删除位置或直接裁图。与前一全量实验中相同256题的projector前后正IG结果做配对比较，原图生成token不一致的题单独列出。

每张图输出原图、红正蓝负的signed IG图、原图叠加图、正IG选择mask，以及每个patch的分数和原图坐标框。按模型真实2×2 block-major顺序还原网格，禁止将存储顺序直接reshape为图像行列。运行时逐图和安装版本的 `get_vision_position_ids` 精确比较坐标，并检查原始patch重注入与原始视觉输出逐元素一致。热力图按每张图的最大归因绝对值单独归一化，颜色强度不能直接跨图比较；高归因patch不自动等于语义物体。

生成预算8192，触顶后依次重跑16384、32768；保留全部尝试、逐条件断点、EOS和最终选项检查。任何最终没有EOS的回答保留、标记异常，不能通过过滤题目提高准确率或发布无截断完成标志。原生推理logit与梯度插值端点分别记录，避免混淆不同数值执行路径。

使用GPU 0–3中的空卡，最多4卡、每进程1卡。前序实验所有推理进程退出且全量结构审计有结果后才允许开始；如果前序仍有生成未终止异常，保留其明确异常状态和审计记录，启动后序实验不会把它改成“完整无异常”。

CPU检查已通过：多个非方形图的patch坐标与安装模型一致；小型真实Qwen3.5视觉模型的原始patch重注入逐元素一致；checkpoint后梯度能返回输入patch且hook可释放；原图热力图和区域框生成；前序仍在运行时依赖屏障阻止启动。

入口：`scripts/queue_patch_embedding_region_ig.py`。运行结果：`results/patch-embedding-region-ig-20261118/`。队列状态见 `queue.json`，各题归因在 `attributions/`、坐标在 `regions/`、图在 `maps/`，最终可浏览 `responses.html`。

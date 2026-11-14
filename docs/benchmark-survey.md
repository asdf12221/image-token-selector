# 空间推理与视觉感知基准调研

调研日期：2026-10-23。选择依据为近期发布、正式论文出处、公开可复现性、任务与现有基准的互补性，以及论文报告的能力缺口。公开下载量和发布时间不能证明训练数据没有污染；下文的“未饱和”仅指对应论文或发布时评测仍有明显提升空间，不代表已经验证 2026 年 10 月全部最新模型。

## 优先选择的 2026 年基准

| 优先级 | 基准与出处 | 规模和能力 | 选择理由 | 评测中需要注意 |
|---|---|---|---|---|
| 高 | **SSI-Bench，ICML 2026**；2026 年 2 月公开 | 1,000 道题；复杂真实三维结构中的几何、拓扑和物理约束 | 相比左右、远近识别，更强调结构可行性。发布榜单最高模型 33.6%，人类 91.6%，具有明显区分度 | 难度来自结构推理，不等于一般视觉感知；保留不同任务的分项表现 |
| 高 | **MultihopSpatial，ECCV 2026**；2026 年 3 月公开 | 4,500 道人工标注测试题；1–3 跳、第一/第三人称视角及目标定位 | 既问答案，也检查答案对应的目标框，能诊断多选题“猜对但没有定位到对象”的问题。论文中的 Gemini-3-Pro Acc@50IoU 为 40.6% | **Acc@50IoU 与纯选择题正确率不同**；必须按官方坐标约定输出定位框。6,791 条训练数据应与测试集分开 |
| 高 | **SpatiaLQA，CVPR 2026**；2026 年 2 月论文、3 月数据仓库 | 9,605 道题、241 个场景；空间关系与逻辑运算结合 | 适合验证空间事实能否支持多步逻辑判断，补充纯感知和单跳关系任务 | HF 仓库主要提供图片；题目和评分代码在 GitHub，必须同时取得。其任务定义不同于单纯空间问答 |
| 探索 | **SpaceCast-Bench，2026 年 10 月预印本**；HF 数据仓库 10 月 8 日创建 | 3,862 道题、182 个场景、16 类任务；静态感知、局部干预预测、整体场景变换 | 本次候选中最新，重点是根据初始观察预测未见的变换结果，而非复述当前场景 | **尚按预印本记录**。多选题要求完整答案集合，整体按 16 类任务做宏平均；与 VSI-Bench 都使用 ScanNet 系列来源，不能仅凭题目新就认定场景独立 |

建议以 SSI-Bench、MultihopSpatial、SpatiaLQA 为新增正式评测候选，用 SpaceCast-Bench 检查预测型空间推理。它们分别覆盖结构约束、可定位的多跳推理、空间逻辑与场景干预，互补性比堆叠同类左右判断题更强。

本次查询官方 HF API 记录的近月下载量分别为 SSI-Bench 277、MultihopSpatial 1,188、SpatiaLQA 425、SpaceCast-Bench 196。该指标会变化、无法覆盖缓存和镜像访问，**仅用于粗略了解公开使用热度，不作为未污染或未刷榜的证据**。

## 已加入下载的其他基准及定位

| 基准 | 能力和用途 | 本次定位 |
|---|---|---|
| VSI-Bench | 5,130 题、288 个视频；视频中的空间记忆与推理 | 用户指定的主评测；按官方 Accuracy/MRA 和任务宏平均计分 |
| SpinBench | 本地完整 test.jsonl 为 2,739 题；旋转、视角与相对姿态 | 用户指定评测；图像必须按题目占位符顺序输入 |
| PerceptionBench | 2026 年 7 月；3,000 题、10 类原子感知能力 | 用户指定评测；正式计分依赖 GPT-oss-120B 语义裁判，不能用简单字符串匹配替代 |
| MMSI-Bench | 1,000 道多图空间智能题 | 作为多视角空间推理的补充 |
| MindCube | 21,154 道题、3,268 张图；认知地图、视角与心理模拟 | 与新基准比较时可作多视角补充；注意训练文件和测试配置区分 |
| 3DSRBench，ICCV 2025 | 三维高度、位置、朝向、多对象关系；含真实与合成图像 | 比较成熟的三维基线；按官方 flip/circular 协议解释结果 |
| CV-Bench | 2,638 例；2D 关系/计数、3D 深度/距离 | 成熟感知基线；官方总体分数为分来源加权，不能直接取全部题的简单平均 |
| BLINK，ECCV 2024 | 多类底层视觉感知任务 | 成熟感知基线；区分公开验证标签与测试划分 |
| MMVP，CVPR 2024 | 300 张图构成视觉易混淆图像对 | 较老，仅作补充；成对评分不能与逐图准确率混淆 |
| EmbSpatial-Bench，ACL 2024 主会 | 3,640 道具身视角空间关系题 | 较老，仅作补充；本次排除 EmbSpatial-SFT 训练数据 |
| VSR，TACL 2023 | 图文空间关系真伪判断；本次选择 zero-shot 划分 | 较老，仅作补充；官方 HF 快照只有标注，COCO 图片需要另行补齐 |

## 数据版本与运行约定

数据保存在项目 `datasets/`。已完成的 HF 下载有 `download_manifest.json`，记录仓库标识、固定提交版本、文件大小和 LFS SHA256。**目录存在不代表下载完成**；只有 manifest 验证通过后才进入评测。SpatiaLQA 另保存 GitHub annotation_provenance.json，记录官方标注的 Git 提交及 blob 哈希。

Qwen3.5-9B 的首轮配置为非思考模式、BF16、SDPA；VSI-Bench 均匀取 32 帧、每帧像素上限 131,072；图像任务每张图像像素上限 1,048,576。VSI-Bench 和 SpinBench 输出上限 16 token，PerceptionBench 256 token。此配置用于可复现的本地基线，**不等同于 PerceptionBench 论文中最高推理预算的榜单设置**。逐题输出、运行配置及最终汇总已归档至 `results/archive/legacy/Qwen3.5-9B-nonthinking/`。

按用户要求，评测使用 4 张 GPU：0、3、4、5。用户明确要求暂不下载 GPT-oss-120B 裁判；当前只安排 PerceptionBench 模型预测，裁判计分保持待处理，不自动下载裁判，也不报告最终准确率。

## 一手来源

- SSI-Bench：[ICML 2026 官方论文页面](https://icml.cc/virtual/2026/poster/99999968)、[作者代码](https://github.com/ccyydd/SSI-Bench)、[作者数据](https://huggingface.co/datasets/cyang203912/SSI-Bench)。
- MultihopSpatial：[作者项目页](https://youngwanlee.github.io/multihopspatial/)、[论文](https://arxiv.org/abs/2603.18892)、[作者数据与字段说明](https://huggingface.co/datasets/etri-vilab/MultihopSpatial)。
- SpatiaLQA：[CVPR 2026 官方论文库](https://openaccess.thecvf.com/content/CVPR2026/html/Xie_SpatiaLQA_A_Benchmark_for_Evaluating_Spatial_Logical_Reasoning_in_Vision-Language_CVPR_2026_paper.html)、[作者代码与标注](https://github.com/xieyc99/SpatiaLQA)、[作者图像数据](https://huggingface.co/datasets/xyc99/SpatiaLQA)。
- SpaceCast-Bench：[论文](https://arxiv.org/abs/2610.12402)、[作者代码](https://github.com/ZJU-REAL/SpaceCast-Bench)、[作者数据与评分说明](https://huggingface.co/datasets/hongxingli/SpaceCast-Bench)。
- VSI-Bench：[作者数据卡](https://huggingface.co/datasets/nyu-visionx/VSI-Bench)、[评测实现](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/main/lmms_eval/tasks/vsibench)。
- SpinBench：[作者代码](https://github.com/ZhangYuyou-10/SpinBench)、[作者数据](https://huggingface.co/datasets/YuyouZhang/SpinBench)。
- PerceptionBench：[官方评测代码及裁判协议](https://github.com/MoonshotAI/PerceptionBench)、[官方数据](https://huggingface.co/datasets/moonshotai/PerceptionBench)。
- 3DSRBench：[ICCV 2025 官方论文库](https://openaccess.thecvf.com/content/ICCV2025/html/Ma_3DSRBench_A_Comprehensive_3D_Spatial_Reasoning_Benchmark_ICCV_2025_paper.html)。
- MMVP：[CVPR 2024 官方论文库](https://openaccess.thecvf.com/content/CVPR2024/html/Tong_Eyes_Wide_Shut_Exploring_the_Visual_Shortcomings_of_Multimodal_LLMs_CVPR_2024_paper.html)。
- EmbSpatial-Bench：[作者论文及 ACL 2024 接收记录](https://arxiv.org/abs/2406.05756)、[作者数据](https://huggingface.co/datasets/Phineas476/EmbSpatial-Bench)。
- VSR：[作者论文及 TACL 版本记录](https://arxiv.org/abs/2205.00363)、[作者零样本数据划分](https://huggingface.co/datasets/cambridgeltl/vsr_zeroshot)。

## 2026-10-24 评测配置修订

上文的首轮短输出/低帧数配置仅保留为历史记录。当前统一协议与重跑说明见 [official-evaluation-audit.md](official-evaluation-audit.md)，新结果目录为 `results/official-aligned-20261024/`。旧结果已加 protocol_audit.json，不能作为官方配置复现结果直接比较。

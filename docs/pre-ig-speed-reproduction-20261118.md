# 少步数 projector 前 Gold-IG：复现与结果位置

任务来源：远程 main 提交 `20ce6ff85f0f1a77cc3e654f8c0e6bc29a4eef9d` 的[实验协议](pre-ig-speed-benchmark-20261118.md)。结果保存在本地 `results/pre-ig-speed-20261118/`；其中 `report.md` 为可读汇总、`summary.json` 为结构化统计。

公开产物：[完整报告及图表](reports/pre-ig-speed-20261118/report.md)。

先在单张空闲 GPU 上运行两题 `smoke`，接着以每卡一个进程运行 `run --worker INDEX --workers N`，按冻结列表分片。所有命令从仓库根目录运行。先后阶段如下：

| 步骤 | 入口 |
|---|---|
| 两题预检、1/5/10 步共同积分及六条件生成 | [run_pre_ig_speed.py](../scripts/run_pre_ig_speed.py) 的 `smoke` / `run` |
| 六题、同一 GPU 独立计时 1/5/10/50 步 | 同上，使用 `timing` |
| 估计快速掩码偏离、配对准确率和自适应回退成本 | [report_pre_ig_speed.py](../scripts/report_pre_ig_speed.py) |
| 同一计时样本实测自适应，50 步时仅补算其余 40 节点 | [benchmark_pre_ig_adaptive.py](../scripts/benchmark_pre_ig_adaptive.py) |
| 按图片及已知场景固定留出 64 题，复核所选方案 | [select_pre_ig_holdout.py](../scripts/select_pre_ig_holdout.py) 与 [verify_pre_ig_holdout.py](../scripts/verify_pre_ig_holdout.py) |

256 题用来比较 1/5/10 步与历史 50 步条件。回退阈值以按组划分的训练折为依据，在不损失超过 1 个百分点的阈值中取最大值，再在该折的留出组上计分。外部留出针对每种保留规则先选择这 256 题上点估计距 50 步不超过 1 个百分点的最少固定步数（候选 5、10）；两者均不满足时，才考虑达到这一门槛且平均少于 40 次反传的自适应方案。若 10 步点估计至少低 3 个百分点，则另测 8 点 Gauss–Legendre。该 1 个百分点规则用于选择复核对象，不能代替带区间的非劣效检验。

CPU 确定性测试覆盖 1/5/10 步及只补 40 节点的 50 步。两题真实 GPU 预检还记录了嵌套与独立 5 步的差异、独立 5 步重复运行差异；实现不把观察到的 BF16 掩码差异抹平。计时报告会记录 50 步复算对历史掩码和分数的偏差。全流程使用正确答案计算归因。

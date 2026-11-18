# 目录调整记录

## 2026-11-18：实验报告导航

根目录 README 改为成果入口，新增[主结果](experiment-results.md)、[失败实验与评测问题](negative-results.md)和[历史实验索引](experiment-index.md)。保留原报告、脚本和本地结果路径，避免改变历史复现入口或断点引用。

## 2026-11-09：两个研究项目

新增 `projects/training-free-steering/` 和 `projects/image-token-selector/` 两个入口。现有实验均归属 Image Token Selector；Training Free Steering 使用自己的 `scripts/`、`results/` 和 `docs/`，未来按需要增加项目专属目录。新项目的结果应写在各自的 `results/` 中。

两项目各有一个 `shared/` 链接，指向工作区统一的 `shared/` 入口，其中链接到根目录的 `models/`、`datasets/`、`third_party/`、`requirements/` 和已有虚拟环境；共享资源不复制。根目录 `evaluation/` 包含通用评测和现有实验模块，供两个项目参考，使用时注意其中实验模块属于 Image Token Selector。共享下载和维护脚本继续位于根目录 `scripts/`。

现有 Image Token Selector 的 `scripts/`、`evaluation/`、`results/`、`docs/` 和 `tests/` 通过链接指向根目录现有位置，实体暂未迁移：脚本通过真实路径确定工作区根目录，许多运行配置、源码摘要及历史记录依赖这些路径。GPU 上存在进程，当前环境无法核实宿主机全部进程，故保留现有路径。确认相关任务结束并检查断点、定时任务及引用后，可再做实体迁移；历史运行元数据中的原始路径应保留作溯源。根目录仍是共享资源和现有实验的兼容入口。

## 2026-10-24

统一代码、环境记录和历史结果的存放位置，并在根目录建立导航。通过同一文件系统内移动完成历史归档，保留原始结果内容。

| 原路径 | 新路径 |
|---|---|
| `models/download_cambrian_s_7b.py` | `scripts/download_cambrian_s_7b.py` |
| `models/download_qwen35_9b.py` | `scripts/download_qwen35_9b.py` |
| `vsibench-environment.txt` | `requirements/vsibench-environment.txt` |
| `results/Cambrian-S-7B-nonthinking/` | `results/archive/legacy/Cambrian-S-7B-nonthinking/` |
| `results/Qwen3.5-9B-nonthinking/` | `results/archive/legacy/Qwen3.5-9B-nonthinking/` |

两份迁移的下载脚本已调整模型目标路径，继续写入项目 `models/`；环境安装脚本的快照目标已调整到 `requirements/`。调研文档同步更新历史结果链接。原始结果文件内部记录的旧路径保留作运行溯源。

导航入口：根目录 `README.md`、`scripts/README.md` 和 `results/README.md`。长期存放规则已写入 `AGENTS.md`。

本轮整理保留运行中的模型、数据、环境、评测源码与当前 campaign 路径，以便四卡 VSI 评测和 Qwen2.5-VL 下载继续使用原断点。

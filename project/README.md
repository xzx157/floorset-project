# FloorSet 芯片布局规划

基于 Intel FloorSet 的 ICCAD 2026 Problem C，研究带面积、连线、引脚及放置约束的矩形布局。官方输入经过学习模型与合法化，输出原始规模的矩形放置。

当前第一阶段 **v003_transformer** 已完成单张 A100 80GB 训练与完整官方验证。模型有 **54,829,419** 个参数，使用 56,000 个原始训练布局；另留出 11,200 个布局，每轮固定验证其中 2,048 个。

| 方法 | 官方公开验证加权成本 ↓ | 硬约束可行 | 保存坐标重评分 |
|---|---:|---:|---|
| 第一阶段 Transformer + 合法化，A100 推理 | **1.853016** | 100/100 | 一致 |
| 传统 GroupFlow，同服务器 CPU | 3.810435 | 100/100 | 一致 |

公开验证覆盖 21～120 模块，保持原始规模，参与调参与权重选择；尚无隐藏测试结论。本地官方运行时间因子固定为 1，耗时单独记录。当前只运行第一阶段，第二阶段由其负责人维护。

先读 [第一阶段 README](ml/initial_placement/README.md)了解具体实现与修改位置，再读 [训练与验证](docs/TRANSFORMER_TRAINING.md)复现。官方接口与评分口径见 [GUIDE](GUIDE.md)，传统对照见 [traditional/README](traditional/README.md)。

服务器课程目录为当前账户 `$HOME/芯片设计自动化/`，包含仓库、专用环境、原始训练数据、权重、完整验证输出与恢复材料。Git 提交代码及精简实验记录。

## 文件介绍

以下列出当前版本的每个 Git 文件及其职责。旧实验代码已从当前工作版本移出，历史仍可通过 Git 和服务器恢复材料追溯。

```text
project/
├── docs/
│   ├── TRANSFORMER_TRAINING.md  架构、训练结果、服务器目录与复现命令
│   ├── environment-a100.txt  已验证的 A100 CUDA 环境依赖
│   └── environment-windows-cpu.txt  传统对照的 Windows CPU 环境记录
├── ml/
│   ├── initial_placement/
│   │   ├── experiments/
│   │   │   ├── versions/
│   │   │   │   └── v003_transformer/
│   │   │   │       ├── runs/
│   │   │   │       │   └── v003_transformer__my_optimizer__cases_all100__20261121_030747_472827_seed20261011/
│   │   │   │       │       ├── config.json  命令、环境及源码、权重和数据指纹
│   │   │   │       │       ├── diagnostics.json  逐例线长、面积和约束违反
│   │   │   │       │       └── summary.json  流程、可行性、成本、耗时和重评分
│   │   │   │       ├── DESIGN.md  本版本算法、约束处理和局限
│   │   │   │       ├── TRAINING.json  训练来源、检查点哈希及最终验证结果
│   │   │   │       ├── contact_repair.py  保持硬约束的分组接触修复
│   │   │   │       ├── flexible.py  边界角色拓扑和可变形稀疏投影
│   │   │   │       ├── input.py  官方条件、token 和关系编码
│   │   │   │       ├── legalize.py  可行种子、候选筛选与硬约束检查
│   │   │   │       ├── loss.py  监督、几何课程与可微位移训练目标
│   │   │   │       ├── model.py  本阶段神经网络及预测头
│   │   │   │       ├── my_optimizer.py  官方求解接口和本版本布局算法
│   │   │   │       └── output.py  面积、同形与固定几何解码
│   │   │   └── INDEX.md  本路线当前正式验证索引
│   │   ├── README.md  本目录入口与文件说明
│   │   ├── fetch_transformer_data.py  固定版本原始分片下载与 SHA-256
│   │   ├── train_transformer.py  单 GPU BF16 训练、验证和恢复
│   │   └── transformer_dataset.py  原始数据读取、分片划分与监督目标
│   ├── layout_refinement/
│   │   ├── README.md  本目录入口与文件说明
│   │   ├── model.py  第二阶段候选收益预测网络
│   │   └── train.py  第二阶段独立训练入口
│   └── README.md  本目录入口与文件说明
├── scripts/
│   ├── experiment_store.py  源码、权重指纹及实验归档索引
│   └── test_optimizer.py  官方评测、保存坐标、重评分及归档
├── tests/
│   ├── test_experiment_store.py  归档及版本保护测试
│   ├── test_groupflow.py  传统布局器硬约束和分组测试
│   └── test_transformer.py  约束编码、形状、梯度及合法化测试
├── traditional/
│   ├── experiments/
│   │   ├── versions/
│   │   │   └── v002_groupflow/
│   │   │       ├── runs/
│   │   │       │   └── v002_groupflow__my_optimizer__cases_all100__20261121_025014_148377_seed20261011/
│   │   │       │       ├── config.json  命令、环境及源码、权重和数据指纹
│   │   │       │       ├── diagnostics.json  逐例线长、面积和约束违反
│   │   │       │       └── summary.json  流程、可行性、成本、耗时和重评分
│   │   │       ├── DESIGN.md  本版本算法、约束处理和局限
│   │   │       └── my_optimizer.py  官方求解接口和本版本布局算法
│   │   ├── INDEX.md  本路线当前正式验证索引
│   │   └── README.md  本目录入口与文件说明
│   └── README.md  本目录入口与文件说明
├── .gitattributes  保护版本源码字节，确保归档指纹一致
├── .gitignore  排除原始数据、权重和完整运行输出
├── AGENTS.md  项目约定、版本保护和单 GPU 资源规则
├── GUIDE.md  官方接口、评分口径和统一评测参数
└── README.md  本目录入口与文件说明
```

服务器生成的大文件也有固定位置，具体路径见[第一阶段 README](ml/initial_placement/README.md)与[训练指南](docs/TRANSFORMER_TRAINING.md)。

| 文件 | 内容 |
|---|---|
| `data/transformer/manifest.json`、`worker_*/layouts_*.th` | 原始数据来源、哈希和分片 |
| `v003_transformer/checkpoints/model.pt` | 第 9 轮部署权重 |
| 同目录 `model.training.json` | 完整训练与部署记录 |
| `runs/<运行名>/solutions.json` | 按原模块编号保存的最终矩形 |
| 同目录 `result.json`、`rescore.json`、`run.log` | 官方结果、重评分和运行日志 |
| 课程目录 `artifacts/training-resume/manifest.json`、`checkpoints/last.pt` | 原训练源码指纹、恢复命令与第 10 轮优化器状态 |

后续修改从新实验版本开始，已归档源码与权重受指纹保护。第一阶段网络改 `model.py`、约束编码改 `input.py`、训练目标改 `loss.py`，布局质量与合法化改 `flexible.py`、`legalize.py`、`contact_repair.py`。

仓库根目录的 [iccad2026contest/](../iccad2026contest/) 是官方模板和评测器，[LiteTensorDataTest/](../LiteTensorDataTest/) 是公开验证集；官方文件保持原样，项目改动限于 `project/`。

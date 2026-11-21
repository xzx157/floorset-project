# FloorSet 芯片布局规划

基于 Intel FloorSet 的 ICCAD 2026 Problem C，研究面积、连线、引脚和放置约束下的矩形布局。第一阶段从官方条件生成原始规模的合法布局，第二阶段由其负责人维护，目前没有接入正式求解。

当前版本为 **v004_compact**：54,829,419 参数的 Transformer，配合向量化合法化与活跃集 IRLS-QP 紧凑化。沿用单张 A100 80GB 上的原始训练；56,000 例参与梯度更新，11,200 例内部留出，每轮固定检查 2,048 例。本轮没有新增训练，选择原内部留出损失最低的第 10 轮权重。

| 方法 | 官方本地验证分 ↓（R=1） | 100 例 solve 合计 | 硬约束可行 |
|---|---:|---:|---:|
| 当前 v004，A100 + CPU 合法化 | **1.669295** | **221.56 秒** | **100/100** |
| v003 不可变对照，同服务器 | 1.853016 | 301.50 秒 | 100/100 |
| 传统 GroupFlow，同服务器 CPU | 3.810435 | 117.25 秒 | 100/100 |

三份记录均通过保存坐标后的官方重评分。与 v003 相比，本轮成本降低约 9.9%，求解时间减少约 26.5%。100 例保持官方原始规模，覆盖 21～120 模块。时间不含模型加载和评分，初始化另列。

**这里是官方本地验证分，不是最终比赛分。** 本地评测固定时间因子为 1；正式比赛按每例跨参赛提交的时间中位数归一化。正式理论下限 0.7，本地理论下限 1.0，0.5 不可达。[评分与计时口径](docs/TIMING_AND_SCORING.md)

公开验证从未进入梯度训练。旧 v003 用过公开验证调参和选权重，历史限制保留。本轮开发只用内部原始分片，额外 24 例内部检查通过后冻结源码、权重与预算，再进行一次完整公开验收，没有反馈到本轮训练或算法修改。尚无隐藏测试结论。

先读[第一阶段文件与修改位置](ml/initial_placement/README.md)，训练来源与命令见[训练指南](docs/TRANSFORMER_TRAINING.md)，官方接口见[GUIDE](GUIDE.md)，传统对照见[传统方法](traditional/README.md)。服务器课程目录为当前账户 `$HOME/芯片设计自动化/`。

## 文件介绍

以下列出当前 Git 版本的每个文件。v003 保留为不可变历史对照，v004 为当前部署。

```text
project/
├── docs/
│   ├── TIMING_AND_SCORING.md  本地与比赛分数区别、理论下限与计时边界
│   ├── TRANSFORMER_TRAINING.md  训练来源、环境、数据划分与复现命令
│   ├── environment-a100.txt  A100 CUDA 环境依赖
│   └── environment-windows-cpu.txt  传统对照的 Windows CPU 环境记录
├── ml/
│   ├── initial_placement/
│   │   ├── experiments/
│   │   │   ├── versions/
│   │   │   │   ├── v003_transformer/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v003_transformer__my_optimizer__cases_all100__20261121_030747_472827_seed20261011/
│   │   │   │   │   │       ├── config.json  评测命令、环境及代码/数据/权重指纹
│   │   │   │   │   │       ├── diagnostics.json  逐例线长、外接面积和约束违反
│   │   │   │   │   │       └── summary.json  逐例成本、可行性、耗时和重评分一致性
│   │   │   │   │   ├── DESIGN.md  该版本的算法、约束处理和局限
│   │   │   │   │   ├── TRAINING.json  历史 v003 的训练来源、权重指纹和结果
│   │   │   │   │   ├── contact_repair.py  保持尺寸与预放置的分组接触修复
│   │   │   │   │   ├── flexible.py  共享宽高比的稀疏约束投影
│   │   │   │   │   ├── input.py  模块、引脚和约束组 token 与关系编码
│   │   │   │   │   ├── legalize.py  候选生成、合法化调度与硬约束检查
│   │   │   │   │   ├── loss.py  监督、几何课程和可微位移训练目标
│   │   │   │   │   ├── model.py  本阶段神经网络与预测头
│   │   │   │   │   ├── my_optimizer.py  本版本官方求解接口与算法入口
│   │   │   │   │   └── output.py  面积、同形和固定几何解码
│   │   │   │   └── v004_compact/
│   │   │   │       ├── runs/
│   │   │   │       │   └── v004_compact__my_optimizer__cases_all100__20261121_124514_622382_seed20261011/
│   │   │   │       │       ├── config.json  评测命令、环境及代码/数据/权重指纹
│   │   │   │       │       ├── diagnostics.json  逐例线长、外接面积和约束违反
│   │   │   │       │       └── summary.json  逐例成本、可行性、耗时和重评分一致性
│   │   │   │       ├── DESIGN.md  该版本的算法、约束处理和局限
│   │   │   │       ├── MODEL.json  当前内部最佳权重、数据隔离规则和完整验收结果
│   │   │   │       ├── TIMING.json  初始化、同步阶段审计与时间因子敏感性分析
│   │   │   │       ├── compact.py  输入条件下的活跃集 IRLS-QP 紧凑化
│   │   │   │       ├── contact_repair.py  保持尺寸与预放置的分组接触修复
│   │   │   │       ├── flexible.py  共享宽高比的稀疏约束投影
│   │   │   │       ├── input.py  模块、引脚和约束组 token 与关系编码
│   │   │   │       ├── kernels.py  向量化扫描线、方向选择与缓存的几何统计
│   │   │   │       ├── legalize.py  候选生成、合法化调度与硬约束检查
│   │   │   │       ├── loss.py  监督、几何课程和可微位移训练目标
│   │   │   │       ├── model.py  本阶段神经网络与预测头
│   │   │   │       ├── my_optimizer.py  本版本官方求解接口与算法入口
│   │   │   │       └── output.py  面积、同形和固定几何解码
│   │   │   └── INDEX.md  本路线正式评测索引
│   │   ├── README.md  本目录入口与具体文件介绍
│   │   ├── fetch_transformer_data.py  固定版本原始分片下载与 SHA-256
│   │   ├── train_transformer.py  单 GPU BF16 训练、内部验证与恢复
│   │   └── transformer_dataset.py  原始分片、内部划分与监督样本
│   ├── layout_refinement/
│   │   ├── README.md  本目录入口与具体文件介绍
│   │   ├── model.py  第二阶段候选收益预测网络
│   │   └── train.py  第二阶段独立训练入口
│   └── README.md  本目录入口与具体文件介绍
├── scripts/
│   ├── benchmark_holdout.py  内部原始分片的成本和时间对比
│   ├── experiment_store.py  源码、权重指纹及归档索引
│   ├── profile_optimizer.py  GPU 同步、分阶段计时与时间因子情景
│   └── test_optimizer.py  官方验证、坐标保存、重评分与归档
├── tests/
│   ├── test_experiment_store.py  归档和版本保护测试
│   ├── test_fast_kernels.py  向量化等价性、连通统计及紧凑化测试
│   ├── test_groupflow.py  传统布局器硬约束和分组测试
│   └── test_transformer.py  约束编码、共享形状、梯度与投影测试
├── traditional/
│   ├── experiments/
│   │   ├── versions/
│   │   │   └── v002_groupflow/
│   │   │       ├── runs/
│   │   │       │   └── v002_groupflow__my_optimizer__cases_all100__20261121_025014_148377_seed20261011/
│   │   │       │       ├── config.json  评测命令、环境及代码/数据/权重指纹
│   │   │       │       ├── diagnostics.json  逐例线长、外接面积和约束违反
│   │   │       │       └── summary.json  逐例成本、可行性、耗时和重评分一致性
│   │   │       ├── DESIGN.md  该版本的算法、约束处理和局限
│   │   │       └── my_optimizer.py  本版本官方求解接口与算法入口
│   │   ├── INDEX.md  本路线正式评测索引
│   │   └── README.md  本目录入口与具体文件介绍
│   └── README.md  本目录入口与具体文件介绍
├── .gitattributes  保护归档源码的字节指纹
├── .gitignore  排除训练数据、权重与完整运行输出
├── AGENTS.md  版本、数据隔离和单 GPU 工作约定
├── GUIDE.md  官方接口与统一评测参数
└── README.md  本目录入口与具体文件介绍
```

大文件保留在服务器课程目录，不提交 Git；具体绝对位置见训练指南。

| 文件 | 内容 |
|---|---|
| `data/transformer/manifest.json`、`worker_*/layouts_*.th` | 原始分片、来源和哈希 |
| `v004_compact/checkpoints/model.pt` | 内部最佳第 10 轮权重 |
| 同目录 `model.training.json` | 原训练完整记录与当前部署关联 |
| `runs/<运行名>/solutions.json` | 按原模块编号保存的最终矩形 |
| 同目录 `result.json`、`rescore.json`、`run.log` | 官方结果、重评分和运行日志 |
| `experiments/benchmarks/holdout-independent24/report.json` | 内部独立对比及源码、权重和数据指纹 |
| 课程目录 `artifacts/training-resume/manifest.json`、`checkpoints/last.pt` | 原训练恢复命令、源码指纹和第 10 轮优化器状态 |

继续改进需创建新版本。网络改 `model.py`，约束表示改 `input.py`，训练目标改 `loss.py`，几何效率与输出质量改 `kernels.py`、`flexible.py`、`legalize.py`、`compact.py`；已归档源码和权重受指纹保护。

仓库根目录的 [iccad2026contest/](../iccad2026contest/) 为官方模板和评测器，[LiteTensorDataTest/](../LiteTensorDataTest/) 为公开验证集。官方文件保持原样，项目改动限于 `project/`。

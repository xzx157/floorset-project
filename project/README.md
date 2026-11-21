# FloorSet 芯片布局规划

基于 Intel FloorSet 的 ICCAD 2026 Problem C，研究给定面积、连线、引脚及放置条件的矩形布局。传统方法与机器学习并列；第一阶段独立完成官方输入到合法输出，第二阶段由其负责人维护，尚未接入正式求解。

当前版本 **v005_neural_physics**：54,829,419 参数 Transformer 提供初值，编译解析梯度优化中心与共享形状，再以二阶锥规划联合合法化。沿用单张 A100 80GB 原第 10 轮权重，本轮无新增梯度训练。

| 结果 | 当前实测 |
|---|---:|
| 官方 Alpha 历史逐例时间参考估分 ↓ | **0.779486**，达到 ≤0.8 目标 |
| 官方本地 R=1 分 ↓ | **1.099050** |
| 原始公开规模 | 100 例，21～120 模块 |
| 官方硬检查 / 非负坐标 / 坐标重评分 | **100/100 / 100/100 / 一致** |
| 全部 solve 时间 | **58.22 秒** |
| 单例均值 / P95 | 0.582 / 1.870 秒 |

参考估分使用[官方 Alpha 时间表](docs/official/README.md)，不是组织方榜单成绩；没有套用隐藏 Beta 时间。公式各项、逐例 CSV 和贡献分解见 [v005 完整结果](ml/initial_placement/experiments/versions/v005_neural_physics/RESULTS.md)。92 例的时间项已经到 0.7 下限，后续主要提升空间是边界、分组与布局质量。

训练 56,000 例；内部留出审计后为 10,752 例，排除 448 个共享参考布局。公开验证从未进入梯度更新，本轮不用于选权重或调参；旧 v003 的公开选择偏差保留说明。旧 v004 有 97 例负坐标，其历史“100/100 可行”仅指公开本地检查器，未满足官方 Q19；旧记录保持原值。[数据协议](docs/DATA_PROTOCOL.md)

先读[第一阶段文件与修改方向](ml/initial_placement/README.md)，训练来源与单 A100 命令见[训练指南](docs/TRANSFORMER_TRAINING.md)，官方接口见[GUIDE](GUIDE.md)，公式及计时见[评分说明](docs/TIMING_AND_SCORING.md)。服务器所有项目材料位于当前账户 `$HOME/芯片设计自动化/`。

## 文件介绍

以下列出本次 Git 版本的每一个文件。v003/v004 为受指纹保护的历史对照，v005 为当前部署；第二阶段文件保持原样。

```text
project/
├── docs/
│   ├── official/
│   │   ├── README.md  目录入口与具体文件介绍
│   │   └── alpha_median_runtimes.csv  原样官方 Alpha 逐例历史中位时间
│   ├── DATA_PROTOCOL.md  数据划分、448 例共享几何排除与历史限制
│   ├── TIMING_AND_SCORING.md  官方公式、Alpha 时间来源与计时边界
│   ├── TRANSFORMER_TRAINING.md  训练来源、单 A100 环境和复现步骤
│   ├── environment-a100.txt  课程 Python 3.10 A100 环境的固定依赖
│   └── environment-windows-cpu.txt  传统方法 Windows CPU 历史环境
├── ml/
│   ├── initial_placement/
│   │   ├── experiments/
│   │   │   ├── versions/
│   │   │   │   ├── v003_transformer/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── v003_transformer__my_optimizer__cases_all100__20261121_030747_472827_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始评测命令、数据/源码/权重与环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和约束违反数
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve 时间与验收状态
│   │   │   │   │   │   └── v003_transformer__my_optimizer__cases_all100__20261121_125948_450716_seed20261011/
│   │   │   │   │   │       ├── config.json  原始评测命令、数据/源码/权重与环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和约束违反数
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve 时间与验收状态
│   │   │   │   │   ├── DESIGN.md  版本算法、约束处理、来源与局限
│   │   │   │   │   ├── TRAINING.json  历史训练来源和权重记录
│   │   │   │   │   ├── contact_repair.py  保持硬条件的分组接触修复
│   │   │   │   │   ├── flexible.py  历史共享宽高比稀疏逐次投影
│   │   │   │   │   ├── input.py  模块、引脚、约束组 token 与关系编码
│   │   │   │   │   ├── legalize.py  合法化调度、候选选择与最终检查
│   │   │   │   │   ├── loss.py  监督、几何课程与可微位移训练目标
│   │   │   │   │   ├── model.py  关系 Transformer 和几何预测头
│   │   │   │   │   ├── my_optimizer.py  该版本官方 MyOptimizer 求解入口
│   │   │   │   │   └── output.py  面积/共享形状解码与固定几何恢复
│   │   │   │   ├── v004_compact/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v004_compact__my_optimizer__cases_all100__20261121_124514_622382_seed20261011/
│   │   │   │   │   │       ├── config.json  原始评测命令、数据/源码/权重与环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和约束违反数
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve 时间与验收状态
│   │   │   │   │   ├── CLEAN_SELECTION.json  完整干净内部集第 9/10 轮检查点复核
│   │   │   │   │   ├── DATA_AUDIT.json  共享参考几何审计摘要与 manifest 指纹
│   │   │   │   │   ├── DESIGN.md  版本算法、约束处理、来源与局限
│   │   │   │   │   ├── MODEL.json  权重来源、冻结指纹及内部选择记录
│   │   │   │   │   ├── TIMING.json  历史同步分阶段计时审计
│   │   │   │   │   ├── compact.py  历史活跃集 IRLS-QP 紧凑化
│   │   │   │   │   ├── contact_repair.py  保持硬条件的分组接触修复
│   │   │   │   │   ├── flexible.py  历史共享宽高比稀疏逐次投影
│   │   │   │   │   ├── input.py  模块、引脚、约束组 token 与关系编码
│   │   │   │   │   ├── kernels.py  向量化扫描线、分离选择和输入质量代理
│   │   │   │   │   ├── legalize.py  合法化调度、候选选择与最终检查
│   │   │   │   │   ├── loss.py  监督、几何课程与可微位移训练目标
│   │   │   │   │   ├── model.py  关系 Transformer 和几何预测头
│   │   │   │   │   ├── my_optimizer.py  该版本官方 MyOptimizer 求解入口
│   │   │   │   │   └── output.py  面积/共享形状解码与固定几何恢复
│   │   │   │   └── v005_neural_physics/
│   │   │   │       ├── alpha_reference/
│   │   │   │       │   ├── per_case.csv  100 例绝对指标、参考值、R/T、权重与分数贡献
│   │   │   │       │   └── score_breakdown.json  Alpha 参考总分、各项因子和贡献
│   │   │   │       ├── runs/
│   │   │   │       │   └── v005_neural_physics__my_optimizer__cases_all100__20261121_142558_119849_seed20261011/
│   │   │   │       │       ├── config.json  原始评测命令、数据/源码/权重与环境指纹
│   │   │   │       │       ├── diagnostics.json  官方逐例线长、面积和约束违反数
│   │   │   │       │       └── summary.json  逐例本地成本、solve 时间与验收状态
│   │   │   │       ├── DESIGN.md  版本算法、约束处理、来源与局限
│   │   │   │       ├── INITIALIZATION.json  新进程导入、加载与合成预编译时间
│   │   │   │       ├── MODEL.json  权重来源、冻结指纹及内部选择记录
│   │   │   │       ├── PROXY_CALIBRATION.json  200 个训练布局标定的代理线距及填充率
│   │   │   │       ├── RESULTS.md  本版完整验收与公式逐项分解
│   │   │   │       ├── conic.py  Clarabel 联合位置/形状的精确面积锥合法化
│   │   │   │       ├── contact_repair.py  保持硬条件的分组接触修复
│   │   │   │       ├── continuous.py  Numba 解析梯度与 L-BFGS-B 中心/形状优化
│   │   │   │       ├── geometry.py  相容 MIB 形状、组树、非负输出和硬检查
│   │   │   │       ├── input.py  模块、引脚、约束组 token 与关系编码
│   │   │   │       ├── kernels.py  向量化扫描线、分离选择和输入质量代理
│   │   │   │       ├── legalize.py  合法化调度、候选选择与最终检查
│   │   │   │       ├── loss.py  监督、几何课程与可微位移训练目标
│   │   │   │       ├── model.py  关系 Transformer 和几何预测头
│   │   │   │       ├── my_optimizer.py  该版本官方 MyOptimizer 求解入口
│   │   │   │       ├── output.py  面积/共享形状解码与固定几何恢复
│   │   │   │       └── topology.py  非重叠 DAG 传递约简
│   │   │   └── INDEX.md  不可覆盖的正式实验运行索引
│   │   ├── README.md  目录入口与具体文件介绍
│   │   ├── fetch_transformer_data.py  固定版本原始分片下载与 SHA-256
│   │   ├── train_transformer.py  单 GPU BF16 训练、内部验证与恢复
│   │   └── transformer_dataset.py  审计清单绑定、干净划分与监督样本
│   ├── layout_refinement/
│   │   ├── README.md  目录入口与具体文件介绍
│   │   ├── model.py  第二阶段候选收益网络，由该阶段负责人维护
│   │   └── train.py  第二阶段独立训练入口
│   └── README.md  目录入口与具体文件介绍
├── scripts/
│   ├── audit_data_split.py  公开精确重复和内部共享几何审计
│   ├── benchmark_holdout.py  干净内部原始任务及明确输入变体的检查
│   ├── experiment_store.py  版本指纹、不可变归档与实验索引
│   ├── profile_optimizer.py  历史 v003/v004 阶段插桩与同步计时
│   ├── score_report.py  原官方公式加 Alpha 时间的逐例复算
│   ├── select_checkpoint.py  全部干净内部集的原权重复核
│   └── test_optimizer.py  官方完整验收、计时、保存坐标和重评分
├── tests/
│   ├── test_data_split.py  共享几何排除和过期清单阻断测试
│   ├── test_experiment_store.py  归档和源码/权重保护测试
│   ├── test_fast_kernels.py  向量化等价性和紧凑化测试
│   ├── test_groupflow.py  传统方法硬约束和分组测试
│   ├── test_physics.py  解析梯度、面积锥、非负和拓扑恢复测试
│   └── test_transformer.py  约束编码、共享形状、梯度和投影测试
├── traditional/
│   ├── experiments/
│   │   ├── versions/
│   │   │   └── v002_groupflow/
│   │   │       ├── runs/
│   │   │       │   └── v002_groupflow__my_optimizer__cases_all100__20261121_025014_148377_seed20261011/
│   │   │       │       ├── config.json  原始评测命令、数据/源码/权重与环境指纹
│   │   │       │       ├── diagnostics.json  官方逐例线长、面积和约束违反数
│   │   │       │       └── summary.json  逐例本地成本、solve 时间与验收状态
│   │   │       ├── DESIGN.md  版本算法、约束处理、来源与局限
│   │   │       └── my_optimizer.py  该版本官方 MyOptimizer 求解入口
│   │   ├── INDEX.md  不可覆盖的正式实验运行索引
│   │   └── README.md  目录入口与具体文件介绍
│   └── README.md  目录入口与具体文件介绍
├── .gitattributes  归档源码、校准与官方时间 CSV 的字节保护
├── .gitignore  训练数据、权重和完整输出的忽略规则
├── AGENTS.md  版本保护、数据隔离与单 GPU 工作约定
├── GUIDE.md  官方接口、环境与统一验收命令
└── README.md  目录入口与具体文件介绍
```

大文件留在服务器课程目录，不提交 Git：

| 文件 | 内容 |
|---|---|
| `ml/initial_placement/data/transformer/manifest.json`、`worker_*/layouts_*.th` | 原始 600 分片、来源和哈希 |
| 同目录 `split_audit.json` | 样本级共享几何排除清单 |
| `v005_neural_physics/checkpoints/model.pt` | 第 10 轮权重，与 v004 同 SHA |
| `v004_compact/checkpoints/model.training.json` | 原训练完整记录 |
| `runs/<运行名>/solutions.json`、`result.json`、`rescore.json`、`run.log` | 原始坐标、完整结果、重评分和日志 |
| `experiments/benchmarks/v005-raw-check24/report.json` | 干净内部原始任务检查 |
| `experiments/benchmarks/v005-check24/report.json` | 明确变换 MIB 输入的内部任务变体检查 |
| 课程目录 `artifacts/training-resume/manifest.json`、`source/.../train_transformer.py`、`checkpoints/last.pt` | 原训练源码和恢复状态 |
| 课程目录 `.venv/bin/python`、`logs/v005-public100.log`、`logs/v005-tests.log` | 独立环境与运行/33 项测试日志 |

继续改进须新建版本。网络改 `input.py/model.py`，训练目标改 `loss.py`，几何和合法化改 `continuous.py/conic.py/geometry.py/legalize.py/contact_repair.py`，效率改 `topology.py/kernels.py`。已归档源码、校准和权重不覆盖。

仓库根目录 [iccad2026contest/](../iccad2026contest/) 为官方模板和评测器，[LiteTensorDataTest/](../LiteTensorDataTest/) 为公开验证集；官方资料保持原样，全部项目改动限于 `project/`。

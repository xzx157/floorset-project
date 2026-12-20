# FloorSet 约束驱动芯片布局 · v160 最终版

v160 面向 ICCAD 2026 Problem C。给定模块面积、连线、引脚和放置约束，求解器按原始编号输出每个矩形的左下角坐标和宽高。目标是交付合法布局，同时降低线长、包围盒面积、软约束罚分和求解时间。

**[运行指南](GUIDE.md) · [方法与结果](docs/FINAL_REPORT.md) · [求解入口](ml/initial_placement/experiments/versions/v160_ecbl_room_q/my_optimizer.py) · [权重与配置](ml/initial_placement/SELECTED.json)**

**[课程报告](report/README.md) · [中文 PDF](report/output/pdf/FloorSet-zh-v8-roles.pdf) · [English PDF](report/output/pdf/FloorSet-v8.pdf) · [双语源码与复算包](report/output/FloorSet-v8-Final.zip)**

## 官方公开验证集结果

单张 NVIDIA A100 80GB PCIe，2 个 CPU 计算线程。每轮用新进程求解全部 100 题，每题包含 21 至 120 个模块。下表给出三轮均值，Cost 越低越好。

| 测试批次 | 100 题用时 | 本地布局 Cost | 缩放时间因子 | 缩放情景 Cost |
|---|---:|---:|---:|---:|
| [12 月 16 日发布测试](model_test/README.md) | 16.003 秒 | 1.055323 | 0.700413 | 0.739213 |
| [12 月 20 日课程报告复测](model_test/report_a100/README.md) | 18.251 秒 | 1.054746 | 0.702725 | 0.741502 |

两批均使用冻结的 v160 入口和权重，各 300 次求解均通过硬约束、非负坐标和原坐标重评分检查。完整 `solve` 包含推理、合法化、几何精修和局部搜索。精修按墙钟时间限额执行，运行波动也可能改变布局。发布批次另测的热缓存构造时间为 4.693 秒。

报告表 1 和表 4 采用第二批。[逐题记录](model_test/report_a100/evidence/public.csv) · [配置与指纹](model_test/report_a100/evidence/audit.json) · [复算脚本](model_test/report_a100/verify_report.py)。本地评分固定时间因子为 1。缩放情景将 Alpha 各题中位用时乘以 25.17/96.4282608（约 26.1%）。实际决赛中位时间未知，公开验证结果不能确定比赛名次。

## 从输入到布局

1. **预测初始布局。** [关系 Transformer](ml/initial_placement/README.md) 将模块、引脚、同形组和接触组放在同一张关系图中，预测模块中心、宽高比与邻接关系。预放置块保留原坐标，兼容的同形组共享形状。
2. **生成合法矩形。** 连续优化和稀疏锥规划消除重叠，恢复面积和固定几何。求解器再调整位置、形状和组内接触，保留已通过检查的布局。
3. **修复局部违反。** 若仍有贴边或分组要求未满足，[房间搜索](ml/layout_refinement/README.md) 尝试交换模块、利用空白或切分区域。学习得到的动作价值函数最多选择 12 个动作逐一验证，首次通过就停止。没有合格动作时返回已有布局。

## 文件介绍

所有相对路径以 `project/` 为起点。官方评测器和原始验证数据位于上一级目录。下表列出 v160 的阅读入口，子目录说明列到具体实现文件。

| 文件 | 用途 |
|---|---|
| [GUIDE.md](GUIDE.md) | 安装依赖、下载和校验权重、运行完整评测 |
| [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md) | 任务、设计、结果与适用范围 |
| [docs/DATA_PROTOCOL.md](docs/DATA_PROTOCOL.md) | 训练数据隔离、去重与验证边界 |
| [docs/TRANSFORMER_TRAINING.md](docs/TRANSFORMER_TRAINING.md) | 学习目标、训练规模、检查点与策略拟合 |
| [ml/README.md](ml/README.md) | 两阶段输入、输出及调用关系 |
| [ml/initial_placement/SELECTED.json](ml/initial_placement/SELECTED.json) | 发布清单，指定求解器、两份权重和文件指纹 |
| [my_optimizer.py](ml/initial_placement/experiments/versions/v160_ecbl_room_q/my_optimizer.py) | 官方接口 `MyOptimizer` 与局部搜索调度 |
| [CHECKPOINTS.json](ml/initial_placement/experiments/versions/v160_ecbl_room_q/CHECKPOINTS.json) | 运行时解析的两个权重路径 |
| [DESIGN.md](ml/initial_placement/experiments/versions/v160_ecbl_room_q/DESIGN.md) | 求解顺序、预算、验收与回退 |
| [model_test/README.md](model_test/README.md) | 计时方法、评分公式和逐题证据 |
| [model_test/v160.json](model_test/v160.json) | 三轮完整评测的机器可读摘要 |
| [scripts/test_optimizer.py](scripts/test_optimizer.py) | 原规模输入、官方评测和原坐标重评分 |
| [scripts/update_file_inventory.py](scripts/update_file_inventory.py) | 校验并更新下方 v160 文件目录 |

<details>
<summary>展开 v160 文档中引用的项目文件</summary>

<!-- release-files:start -->
```text
project/
├── docs/
│   ├── evidence/
│   │   ├── CLEAN_SELECTION.json
│   │   └── DATA_AUDIT.json
│   ├── official/
│   │   ├── README.md
│   │   └── alpha_median_runtimes.csv
│   ├── DATA_PROTOCOL.md
│   ├── FINAL_REPORT.md
│   ├── RL_HANDOFF_V2.md
│   ├── RL_SEARCH_V3.md
│   ├── TRANSFORMER_TRAINING.md
│   └── environment-a100-v160.txt
├── ml/
│   ├── initial_placement/
│   │   ├── experiments/
│   │   │   └── versions/
│   │   │       ├── v020_refined_reference/
│   │   │       │   ├── CHECKPOINT.json
│   │   │       │   ├── CHECKPOINT.md
│   │   │       │   ├── PROXY_CALIBRATION.json
│   │   │       │   ├── input.py
│   │   │       │   ├── loss.py
│   │   │       │   ├── model.py
│   │   │       │   ├── output.py
│   │   │       │   └── proxy.py
│   │   │       ├── v044_shared_geometry_budget/
│   │   │       │   └── polish.py
│   │   │       ├── v048_exact_geometry/
│   │   │       │   ├── geometry.py
│   │   │       │   └── sweep.py
│   │   │       ├── v049_timed_contact_repair/
│   │   │       │   └── repair.py
│   │   │       ├── v050_ecbl_slot_search/
│   │   │       │   ├── search.py
│   │   │       │   └── slots.py
│   │   │       ├── v097_clarabel011_qdldl/
│   │   │       │   └── backend.py
│   │   │       ├── v125_skip_zero_work/
│   │   │       │   └── geometry.py
│   │   │       ├── v126_direct_lbfgsb/
│   │   │       │   └── driver.py
│   │   │       ├── v142_single_quality17/
│   │   │       │   └── legalize.py
│   │   │       ├── v154_cached_kernels/
│   │   │       │   └── cache.py
│   │   │       ├── v157_lean_legalization/
│   │   │       │   └── energy.py
│   │   │       ├── v158_sparse_projection/
│   │   │       │   ├── DESIGN.md
│   │   │       │   ├── my_optimizer.py
│   │   │       │   └── projection.py
│   │   │       ├── v159_boundary_slack/
│   │   │       │   ├── CONFIG.json
│   │   │       │   ├── DESIGN.md
│   │   │       │   └── my_optimizer.py
│   │   │       └── v160_ecbl_room_q/
│   │   │           ├── CHECKPOINTS.json
│   │   │           ├── DESIGN.md
│   │   │           └── my_optimizer.py
│   │   ├── README.md
│   │   ├── SELECTED.json
│   │   ├── fetch_transformer_data.py
│   │   ├── train_transformer.py
│   │   └── transformer_dataset.py
│   ├── layout_refinement/
│   │   ├── experiments/
│   │   │   └── versions/
│   │   │       ├── v003_topology_ppo/
│   │   │       │   └── ecbl.py
│   │   │       └── v067_ecbl_room_q/
│   │   │           ├── checkpoints/
│   │   │           │   └── larger12.npz
│   │   │           ├── DESIGN.md
│   │   │           ├── TRAINING.json
│   │   │           ├── collect.py
│   │   │           ├── data.py
│   │   │           ├── evaluate.py
│   │   │           ├── policy.py
│   │   │           ├── rooms.py
│   │   │           ├── search.py
│   │   │           └── train.py
│   │   ├── README.md
│   │   └── geometry.py
│   └── README.md
├── model_test/
│   ├── target35/
│   │   └── environment-clarabel011.txt
│   ├── timing_reference/
│   │   ├── README.md
│   │   ├── alpha_top5.csv
│   │   ├── estimated_final_medians.csv
│   │   ├── score_scenarios.py
│   │   └── sources.json
│   ├── v159_v160_a100/
│   │   ├── a100/
│   │   │   └── v160_20261216_matched/
│   │   │       ├── RESULTS.md
│   │   │       ├── SOURCE_AUDIT.json
│   │   │       ├── TIME_FACTORS.json
│   │   │       ├── config.json
│   │   │       ├── initialization.json
│   │   │       └── monitor.json
│   │   ├── candidate_v160/
│   │   │   └── a100/
│   │   │       └── v160_20261216_matched/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv
│   │   │           │   │   └── scenarios.json
│   │   │           │   ├── run/
│   │   │           │   │   └── summary.json
│   │   │           │   └── scores/
│   │   │           │       └── per_case.csv
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv
│   │   │           │   │   └── scenarios.json
│   │   │           │   ├── run/
│   │   │           │   │   └── summary.json
│   │   │           │   └── scores/
│   │   │           │       └── per_case.csv
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv
│   │   │               │   └── scenarios.json
│   │   │               ├── run/
│   │   │               │   └── summary.json
│   │   │               └── scores/
│   │   │                   └── per_case.csv
│   │   ├── ASSET_PROVENANCE.json
│   │   ├── HARDWARE.json
│   │   ├── PLAN.json
│   │   ├── README.md
│   │   ├── RESULTS.md
│   │   ├── init_audit.py
│   │   ├── job.py
│   │   ├── run_a100.py
│   │   └── summarize.py
│   ├── README.md
│   └── v160.json
├── scripts/
│   ├── audit_data_split.py
│   ├── experiment_store.py
│   ├── fit_quality_proxies.py
│   ├── score_report.py
│   ├── test_optimizer.py
│   └── update_file_inventory.py
├── tests/
│   ├── test_data_split.py
│   └── test_ecbl_room_q.py
├── GUIDE.md
└── README.md
```
<!-- release-files:end -->

</details>

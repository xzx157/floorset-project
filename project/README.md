# 约束驱动的芯片布局

基于Intel FloorSet与ICCAD2026 Problem C，输入原始面积、连线、引脚和放置约束，输出原编号二维矩形。关系Transformer提供布局预测，连续/锥/几何优化完成合法化与精修。官方原始源码与数据在仓库根目录，项目实现与文档统一位于 `project/`。

**Windows CPU 最新候选 [v160_ecbl_room_q](ml/initial_placement/experiments/versions/v160_ecbl_room_q/DESIGN.md)** 在 v159 后追加 ECBL 房间动作搜索。与 v159 在官方公开验证集正反序各跑 100 题，平均布局 Cost 从 1.064701 降至 **1.057851**，主含时情景估分从 0.750732 降至 **0.747981**，首轮含时估分略升。内部独立复核中同预算规则优于学习排序，尚未在 A100 复测。[CPU 入口](ml/initial_placement/experiments/versions/v160_ecbl_room_q/my_optimizer.py) · [两轮明细](ml/initial_placement/experiments/versions/v160_ecbl_room_q/VALIDATION.json) · [训练与消融](ml/layout_refinement/experiments/versions/v067_ecbl_room_q/DESIGN.md)

上一版 [v159_boundary_slack](ml/initial_placement/experiments/versions/v159_boundary_slack/DESIGN.md) 与 v156 在官方公开验证集正反序各跑 100 题，布局 Cost 两轮均值从 1.074415 降至 **1.064504**。首轮基线耗时异常。反序复测中，主含时情景估分从 0.761572 降至 **0.750300**，完整求解从 33.919 秒降至 29.344 秒。[两轮明细](ml/initial_placement/experiments/versions/v159_boundary_slack/VALIDATION.json)

当前 A100 推荐 **v156_cached_position**，入口和共享v020权重见 [SELECTED.json](ml/initial_placement/SELECTED.json)。同一张A100、三轮完整官方公开100题，全部900次硬合法、非负并通过原坐标重评分。

| 三轮均值 | v057固定质量参照 | v124原推荐 | v156采用 |
|---|---:|---:|---:|
| 完整100题solve秒 | 71.091489 | 33.237418 | **21.192944** |
| 布局R=1 Cost | 1.032918538 | 1.044904161 | 1.075138280 |
| 主时间情景Cost | 0.880473860 | 0.769477455 | **0.761643126** |

相对同批v124，耗时降低 **36.24%**，主情景Cost降低 **1.02%**；布局Cost相对固定v057增加 **4.09%**，满足5%限额。三轮21.335、21.072、21.172秒，不挑最快轮次。初始化单列：已有本机原生缓存时，新进程构造均值 **5.041秒**，同批v124为20.164秒；首次编译记录另存。[完整结果、公式、初始化与证据](model_test/speed_floor/a100/speed_floor_20261204_165800/RESULTS.md)

主时间分母使用Alpha逐题中位数×0.2610230631，是最终时间基准的估算，**不是隐藏集或排行榜实分**。原Alpha分母下时间已饱和，本版Cost会上升；不宣称每个情景或每道题均改善。[分母来源](model_test/timing_reference/README.md) · [完整敏感性](model_test/speed_floor/a100/speed_floor_20261204_165800/FORMULA_TERMS.json)

## 运行与修改位置

- [运行指南](GUIDE.md)：基础环境、共享checkpoint、统一官方命令；[本轮复现](model_test/speed_floor/README.md)。
- [第一阶段](ml/initial_placement/README.md)：约束到合法布局，包括神经网络、合法化和本阶段全部精修；[具体实现](model_test/speed_floor/METHOD.md)。
- [第二阶段](ml/layout_refinement/README.md)：独立负责人维护的布局改进研究，本轮代码保持原样。
- [传统路线](traditional/README.md)：原GroupFlow对照。
- [测试索引](model_test/README.md)：旧四方案、历史循环、35秒目标和本轮21秒结果，分别保留原批次。

本轮不训练、不量化，沿用v020第10轮54,829,419参数FP32关系Transformer。输入、模型和解码分别位于v020的input.py、model.py、output.py。主要加速来自减少质量追加起点、去掉精确形状精修和零预算准备、直接L-BFGS-B驱动；保留原连续迭代、初始锥投影、完整位置QP、接触修复与最终硬检查。本机编译缓存另外缩短启动，缓存不含题目答案。[v156设计及核心文件](ml/initial_placement/experiments/versions/v156_cached_position/DESIGN.md)

已测源码和预算不覆盖。后续实验应创建新版本；训练修改原Transformer输入/网络/输出，搜索策略修改v142私有合法化链，位置精修改v125私有几何链，算子接口修改v126驱动。当前采用状态始终以SELECTED.json为准。

## v159 / v160新增A100测评（2026-12-16）

本轮只对已有归档版本测试；实际部署入口仍由SELECTED.json指定。同一单张A10080GB PCIe、2线程、每版三轮完整100题，两批共1800次均硬合法、非负且原坐标重评分一致。

| 第二批同机三轮均值 | v159 | v160 |
|---|---:|---:|
| 完整100题solve秒 | 15.908400 | 16.002674 |
| 布局R=1 Cost | 1.056334347 | 1.055322952 |
| 主时间情景Cost | 0.739721010 | 0.739212914 |

v160布局Cost降低0.0957%、主情景Cost降低0.0687%，平均多用0.094秒；耗时差小于轮间波动。时间项接近0.7下限，主情景仍是Alpha时间缩放估算，不是排行榜实分。[完整报告、时间项、初始化与局限](model_test/v159_v160_a100/RESULTS.md) · [原权重来源与SHA](model_test/v159_v160_a100/ASSET_PROVENANCE.json)

## 文件介绍

下面逐个列出维护的文件及职责。原始布局、完整日志和内部原数据留服务器；模型通过[Release](https://github.com/xzx157/floorset-project/releases/tag/v020-checkpoint)下载。历史候选和失败保留用于审计，实际推荐入口以SELECTED.json为准。

<details>
<summary>展开文件级目录与说明</summary>

```text
project/
├── docs/
│   ├── evidence/
│   │   ├── CLEAN_SELECTION.json  具名实验、审计或性能证据与指纹
│   │   └── DATA_AUDIT.json  具名实验、审计或性能证据与指纹
│   ├── official/
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   └── alpha_median_runtimes.csv  具名实验或官方参考的逐例表
│   ├── DATA_PROTOCOL.md  该主题的协议、来源、实施及复现说明
│   ├── FINAL_REPORT.md  该主题的协议、来源、实施及复现说明
│   ├── GRAPH_PPO_RETRAIN_20261124.md  纠正PPO职责迁移，汇总原拓扑Actor重训、对照及局限
│   ├── GUIDED_TOPOLOGY_EVALUATION_20261123.md  大候选池与延迟精评的消融、真实搜索量和质量回退诊断
│   ├── PPO_DIAGNOSIS_20261123.md  现有PPO瓶颈、配对诊断与下一轮消融计划
│   ├── PPO_RETRAIN_20261124.md  现有PPO失效原因、新任务对齐及独立重训方案
│   ├── QUALITY_TARGET_ALIGNMENT_20261123.md  参考校准、优化后预测、选择错序和完整布局质量的分层验证
│   ├── RL_GRAPH_TRAINING_V1.md  保持13/36输入和拓扑搜索职责的图排名PPO训练协议
│   ├── RL_HANDOFF.md  该主题的协议、来源、实施及复现说明
│   ├── RL_HANDOFF_V2.md  该主题的协议、来源、实施及复现说明
│   ├── RL_OBSERVATION_V2.md  完整软约束统计、13/36维输入和v2策略权重协议
│   ├── RL_QUALITY_BUDGET_V2.md  计划LP数条件输入、前缀目标和实际工作量计数协议
│   ├── RL_QUALITY_TARGET_V1.md  统一官方gap形式、固定预测参考与优化后质量监督协议
│   ├── RL_SEARCH_V3.md  该主题的协议、来源、实施及复现说明
│   ├── RL_SEARCH_V4.md  拓扑候选图、规范解码、快筛预算与延迟尺寸精评协议
│   ├── RL_SEARCH_V5.md  实际矩形邻域、固定 room 初始 LP 和算子 Q 预算协议
│   ├── RL_SEARCH_V6.md  v020 残余贴边、分组、单轴精修及质量守卫
│   ├── RL_SEARCH_V7.md  Transformer 合法化、拓扑调度和终局几何 A 的交接协议
│   ├── RL_SELECTION_PPO_V1.md  精评选择Actor/Critic、历史最优奖励及缓存交互计数协议
│   ├── SOFT_OBSERVATION_EVALUATION_20261123.md  新版PPO双种子质量、软约束、时间与布局对照结果
│   ├── TRANSFORMER_TRAINING.md  该主题的协议、来源、实施及复现说明
│   ├── environment-a100-v057.txt  对应运行环境的固定依赖
│   ├── environment-a100.txt  对应运行环境的固定依赖
│   └── environment-windows-cpu.txt  对应运行环境的固定依赖
├── ml/
│   ├── initial_placement/
│   │   ├── experiments/
│   │   │   ├── versions/
│   │   │   │   ├── v020_refined_reference/
│   │   │   │   │   ├── alpha_reference/
│   │   │   │   │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │   │   │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── v020_refined_reference__my_optimizer__cases_0-49-99__20261125_215239_262672_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── v020_refined_reference__my_optimizer__cases_all100__20261126_021123_735885_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v020_refined_reference__my_optimizer__cases_all100__20261126_092253_515085_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINT.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── CHECKPOINT.md  该主题的协议、来源、实施及复现说明
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   │   │   │   ├── PROFILE.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── PROXY_CALIBRATION.json  仅训练数据拟合的输入代理校准
│   │   │   │   │   ├── QUALITY_AUDIT.json  逐例质量比较及保护条件审计
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── conic.py  位置/形状联合面积锥合法化
│   │   │   │   │   ├── contact_repair.py  保持硬几何的短程分组接触修复
│   │   │   │   │   ├── continuous.py  中心/共享形状的连续候选优化
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   ├── input.py  模块、引脚、约束组token及关系编码
│   │   │   │   │   ├── kernels.py  缓存质量统计、关系选择与几何内核
│   │   │   │   │   ├── legalize.py  候选生成、搜索调度及硬合法检查
│   │   │   │   │   ├── loss.py  原训练监督、几何和位移目标
│   │   │   │   │   ├── model.py  神经网络架构和预测头
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   ├── neighborhood.py  共享形状、可移动外框与线长支撑平面搜索
│   │   │   │   │   ├── output.py  面积/共享形状解码和固定几何恢复
│   │   │   │   │   ├── polish.py  固定尺寸QP、原始指标与质量保护
│   │   │   │   │   ├── proxy.py  输入/原神经输出特征和训练参考成本代理
│   │   │   │   │   ├── scanline.py  逐位等价的Numba扫描线候选
│   │   │   │   │   └── topology.py  分离DAG的提取、验证或传递边约简
│   │   │   │   ├── v023_topology_ppo/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── README.md  目录入口、文件级介绍与修改位置
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v032_deferred_quality/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── v032_deferred_quality__my_optimizer__cases_0-49-99__20261123_185452_064784_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v032_deferred_quality__my_optimizer__cases_0-49-99__20261125_201411_421633_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v038_operator_q/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── v038_operator_q__my_optimizer__cases_0-49-99__20261125_201348_642330_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v038_operator_q__my_optimizer__cases_all100__20261125_201446_200203_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v039_v020_operator_q/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── paired_20261125_215114/
│   │   │   │   │   │   │   └── internal_summary.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │   ├── v039_v020_operator_q__my_optimizer__cases_0-49-99__20261125_215254_870662_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v039_v020_operator_q__my_optimizer__cases_all100__20261125_224259_656745_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v040_v020_contacts/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── v040_v020_contacts__my_optimizer__cases_0-49-99__20261125_223620_241530_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── v040_v020_contacts__my_optimizer__cases_all100__20261125_223715_882010_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v040_v020_contacts__my_optimizer__cases_all100__20261125_224643_241601_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v041_topology_a_q/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── v041_topology_a_q__my_optimizer__cases_0-49-99__20261126_013120_715934_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v041_topology_a_q__my_optimizer__cases_all100__20261126_014520_085618_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v042_topology_a_raw/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v042_topology_a_raw__my_optimizer__cases_all100__20261126_015340_788879_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v043_topology_rollout_q/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v043_topology_rollout_q__my_optimizer__cases_all100__20261126_021538_765403_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v044_shared_geometry_budget/
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   └── polish.py  固定尺寸QP、原始指标与质量保护
│   │   │   │   ├── v045_measured_geometry_budget/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── v045_measured_geometry_budget__my_optimizer__cases_all100__20261126_025602_866482_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v045_measured_geometry_budget__my_optimizer__cases_all100__20261127_002136_677596_seed20261011/
│   │   │   │   │   │       ├── alpha_summary.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v046_uncapped_geometry/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v046_uncapped_geometry__my_optimizer__cases_all100__20261126_091438_414803_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v047_public_uncapped_topology/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v047_public_uncapped_topology__my_optimizer__cases_all100__20261126_094233_671169_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       ├── portfolio.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── report.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v048_exact_geometry/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── 20261127_internal48_warm/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── v048_exact_geometry__my_optimizer__cases_all100__20261127_002431_446408_seed20261011/
│   │   │   │   │   │   │   ├── alpha_summary.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── v048_exact_geometry__my_optimizer__cases_all100__20261202_011539_441339_seed20261011/
│   │   │   │   │   │   │   ├── alpha_summary.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v048_exact_geometry__my_optimizer__cases_all100__20261202_014106_589909_seed20261011/
│   │   │   │   │   │       ├── alpha_summary.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── sweep.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v049_timed_contact_repair/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── 20261202_014106_202_public_paired_retest/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── 20261202_internal36/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── 20261202_public_paired/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── v049_timed_contact_repair__my_optimizer__cases_all100__20261202_012152_347012_seed20261011/
│   │   │   │   │   │   │   ├── alpha_summary.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v049_timed_contact_repair__my_optimizer__cases_all100__20261202_014259_588131_seed20261011/
│   │   │   │   │   │       ├── alpha_summary.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── timing_probe/
│   │   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   │   └── report.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── repair.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v050_ecbl_slot_search/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── 20261202_internal24/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── 20261202_internal36/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── 20261202_public_paired/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v050_ecbl_slot_search__my_optimizer__cases_all100__20261202_031953_894234_seed20261011/
│   │   │   │   │   │       ├── alpha_summary.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── timing_probe/
│   │   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   │   └── report.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │   │   │   └── slots.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v051_residual_cone/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── 20261202_development12/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── 20261202_internal24/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── 20261202_public_paired/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── 20261202_residual9/
│   │   │   │   │   │   │   ├── gate_replay.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   ├── 20261202_topology_ablation/
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   │   └── v051_residual_cone__my_optimizer__cases_0-49-99__20261202_130521_408042_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── timing_probe/
│   │   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   │   └── report.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v052_compiled_geometry/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── audit_internal.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── audit_operators.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── kernels.py  缓存质量统计、关系选择与几何内核
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   ├── profile_internal.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v053_compiled_contacts/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── audit_operators.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── kernels.py  缓存质量统计、关系选择与几何内核
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   ├── position.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v054_eager_kernels/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── kernels.py  缓存质量统计、关系选择与几何内核
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v055_preserved_refinement/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── audit_fixed_stage.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v056_sparse_legalization/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── audit_fixed_stage.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── conic.py  位置/形状联合面积锥合法化
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v057_preserved_refinement/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── audit_fixed_stage.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v058_monotone_terminal/
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── audit_terminal.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v059_compiled_pipeline/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── continuous.py  中心/共享形状的连续候选优化
│   │   │   │   │   ├── legalize.py  候选生成、搜索调度及硬合法检查
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v060_short_geometry/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v061_exact_only/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v062_short_initial/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v063_single_start/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v064_adaptive_geometry/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── adaptive.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v065_adaptive_one/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v066_adaptive_two/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v067_scripted_transformer/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   ├── prepare.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   └── script_model.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v068_cuda_graph/
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── graph_model.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v069_unfrozen_transformer/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v070_long_shape/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v071_shape_only/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v072_two_exact/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v073_official_short/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── PUBLIC_EVIDENCE.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v074_first41/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── legalize.py  候选生成、搜索调度及硬合法检查
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v075_first17/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v076_confidence125/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v077_confidence135/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v078_confidence150/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v079_confidence200/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v080_confidence300/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── legalize.py  候选生成、搜索调度及硬合法检查
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v081_confidence500/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v082_feasibility_restart/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v083_short_continuous/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v084_half_continuous/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v085_min_continuous/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v086_half_geometry/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v087_exact_geometry_only/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v088_no_shape_neighborhood/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v089_release_pipeline/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── model.py  神经网络架构和预测头
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── output.py  面积/共享形状解码和固定几何恢复
│   │   │   │   ├── v090_no_geometry/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v091_position_only/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v092_minimal_exact/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v093_selected_pipeline/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── PUBLIC_EVIDENCE.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v094_three_start_short/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v095_three_start_min/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v096_three_start_moderate/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v097_clarabel011_qdldl/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── backend.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v098_clarabel011_faer/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v099_faer_short/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v100_gap_relaxed/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v101_gap_loose/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v102_refinement_short/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v103_one_projection/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v104_gap_one_projection/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v105_faer_sequential/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v106_soft_guard/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── legalize.py  候选生成、搜索调度及硬合法检查
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v107_soft_guard_one/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v108_soft_guard_150/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v109_soft_guard_125/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v110_soft_guard_two150/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v111_residual_soft_guard/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── legalize.py  候选生成、搜索调度及硬合法检查
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v112_residual_one/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v113_residual_rate02/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v114_residual_rate04/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v115_residual_rate06/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v116_residual_two02/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v117_projection_no_shapes/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v118_projection_half_geometry/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v119_projection_exact_only/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v120_projection_no_qp/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v121_projection_short_shapes/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v122_projection_micro_geometry/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v123_projection_guarded_qp/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v124_projection_full_qp/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── PUBLIC_EVIDENCE.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v125_skip_zero_work/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v126_direct_lbfgsb/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── SCIPY_LICENSE.txt  L-BFGS-B派生驱动保留的SciPy许可证
│   │   │   │   │   ├── driver.py  原L-BFGS-B内核的低开销反向通信驱动
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v127_scoped_tf32/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v128_scoped_bfloat16/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v129_restart125/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v130_restart150/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v131_feasibility_restarts/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v132_proxy_exit0/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v134_proxy_exit02/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v135_exact_saturation0/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v137_exact_saturation03/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v139_fp16_forward/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v140_sequential_recovery/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── legalize.py  候选生成、搜索调度及硬合法检查
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v142_single_quality17/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── legalize.py  候选生成、搜索调度及硬合法检查
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v143_single_quality41/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v144_exact_gate03/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v145_exact_gate06/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v147_position_only/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v148_single17_gate06/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v149_single17_gate06_tf32/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v150_single17_position/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v151_lbfgs_memory10/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── runtime.py  该模块对应的数据、模型或几何实现
│   │   │   │   ├── v152_lbfgs_memory5/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v154_cached_kernels/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── cache.py  第一阶段原生几何核的持久编译缓存
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v155_cached_gate06/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v156_cached_position/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部比较、样本与源码指纹
│   │   │   │   │   ├── PUBLIC_EVIDENCE.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v157_lean_legalization/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │   │   │   ├── conic.py  位置/形状联合面积锥合法化
│   │   │   │   │   ├── energy.py  该模块对应的数据、模型或几何实现
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v158_sparse_projection/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │   │   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   │   └── projection.py  可分线长二次模型、共享形状面积界与稀疏锥投影
│   │   │   │   ├── v159_boundary_slack/
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── CONFIG.json  具名实验、审计或性能证据与指纹
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   └── v160_ecbl_room_q/
│   │   │   │       ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │       ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │       ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │   │       └── my_optimizer.py  复用 v159 的 ECBL 房间，按 v067 动作价值追加局部搜索
│   │   │   └── INDEX.md  全部正式运行及结果索引
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── SELECTED.json  具名实验、审计或性能证据与指纹
│   │   ├── fetch_transformer_data.py  固定原始分片下载和SHA校验
│   │   ├── requirements-test.txt  OSQP 0.6 compatibility dependency for legacy initial-placement tests
│   │   ├── train_transformer.py  单GPU训练、内部验证和恢复
│   │   └── transformer_dataset.py  原始分片、审计绑定、允许几何和干净划分
│   ├── layout_refinement/
│   │   ├── experiments/
│   │   │   └── versions/
│   │   │       ├── v001_lp_geometry/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── checks.py  实际矩形硬检查和三类软约束违反统计
│   │   │       │   ├── contracts.py  阶段输入适配、掩码、配置和结果类型
│   │   │       │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │       │   ├── objective.py  固定输入尺度的搜索代理目标
│   │   │       │   ├── topology.py  分离DAG的提取、验证或传递边约简
│   │   │       │   └── validate.py  合成验证、运行指标和源码指纹记录
│   │   │       ├── v002_fixed_rooms/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── checks.py  实际矩形硬检查和三类软约束违反统计
│   │   │       │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │       │   ├── rooms.py  固定room分区、给定尺寸和block映射校验
│   │   │       │   └── validate.py  合成验证、运行指标和源码指纹记录
│   │   │       ├── v003_topology_ppo/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── cases.py  合成输入和内部训练初值适配
│   │   │       │   ├── ecbl.py  ECBL三序列、空房间和墙约束图解码
│   │   │       │   ├── environment.py  拓扑候选、原始布局与策略观测提取
│   │   │       │   ├── infer.py  从初值或合成输入执行轮末评价推理
│   │   │       │   ├── ppo.py  分类策略、价值估计、GAE与PPO更新
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   ├── sizing.py  固定拓扑的尺寸搜索和逐候选位置LP
│   │   │       │   ├── train.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── validate.py  合成验证、运行指标和源码指纹记录
│   │   │       ├── v004_floorset_training/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── cases.py  合成输入和内部训练初值适配
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v005_groupflow_training/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── cases.py  合成输入和内部训练初值适配
│   │   │       │   ├── train.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── validate.py  合成验证、运行指标和源码指纹记录
│   │   │       ├── v006_annealed_sizing/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   ├── sizing.py  固定拓扑的尺寸搜索和逐候选位置LP
│   │   │       │   └── validate.py  合成验证、运行指标和源码指纹记录
│   │   │       ├── v007_annealed_reward_ppo/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── cases.py  合成输入和内部训练初值适配
│   │   │       │   ├── checkpoint.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── train.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── validate.py  合成验证、运行指标和源码指纹记录
│   │   │       ├── v008_sizing_first/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   ├── topology_ablation.py  不限时比较拓扑搜索与等次数尺寸重启
│   │   │       │   └── validate.py  合成验证、运行指标和源码指纹记录
│   │   │       ├── v010_soft_observation/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── environment.py  拓扑候选、原始布局与策略观测提取
│   │   │       │   ├── inference.py  尺寸优先推理和新版策略观测
│   │   │       │   ├── policy.py  CPU策略、观测版本与旧权重迁移
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v011_guided_topology/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── environment.py  拓扑候选、原始布局与策略观测提取
│   │   │       │   ├── screening.py  输入代理快评分与向量化软约束统计
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v012_budgeted_guided/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v013_calibrated_quality/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── environment.py  拓扑候选、原始布局与策略观测提取
│   │   │       │   ├── features.py  允许输入与精评前原始拓扑的显式质量特征
│   │   │       │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   │       │   ├── greedy.py  统一目标下的初始尺寸与局部贪心评价
│   │   │       │   ├── models.py  质量回归/树集成模型及严格权重模式
│   │   │       │   ├── objective.py  固定输入尺度的搜索代理目标
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   └── sizing.py  固定拓扑的尺寸搜索和逐候选位置LP
│   │   │       ├── v014_bounded_quality/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── environment.py  拓扑候选、原始布局与策略观测提取
│   │   │       │   ├── models.py  质量回归/树集成模型及严格权重模式
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v015_deferred_quality/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v016_work_control/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── FIXED_WORK.json  三方法等实际LP量对照、聚类区间和完整性审计
│   │   │       │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── TIMED_WORK.json  独立限时对照、实际LP量及配对聚类统计
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── engine.py  固定工作量搜索、LP前缀及限时预算调度
│   │   │       │   ├── greedy.py  统一目标下的初始尺寸与局部贪心评价
│   │   │       │   ├── model.py  计划LP预算条件树模型的角色与目标加载校验
│   │   │       │   └── sizing.py  固定拓扑的尺寸搜索和逐候选位置LP
│   │   │       ├── v017_selection_ppo/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── INTERNAL_TABLES.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── PREVIOUS_COMPARISON.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── STATUS.md  该主题的协议、来源、实施及复现说明
│   │   │       │   ├── features.py  Grouping/MIB/边界及墙松弛统计与预算上下文
│   │   │       │   ├── policy.py  94/178维选择Actor/Critic与严格新权重格式
│   │   │       │   ├── search.py  统一候选池、原始最佳保护和PPO真实精评调度
│   │   │       │   ├── simulator.py  仅在动作执行后揭示结果的反事实选择环境
│   │   │       │   └── train.py  纯PPO、监督热启动及热启动后PPO的整题留出训练
│   │   │       ├── v018_graph_ppo/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── EVALUATION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── inference.py  原GuidedTopologyRefiner与新奖励权重元数据的严格加载
│   │   │       │   ├── rollout.py  完整候选随机排序、原拓扑搜索规则与真实末端尺寸评价
│   │   │       │   └── train.py  保留拓扑Actor职责、对齐实际搜索及最终尺寸评价的PPO训练
│   │   │       ├── v019_graph_advantage/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── EVALUATION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   └── train.py  保留拓扑Actor职责、对齐实际搜索及最终尺寸评价的PPO训练
│   │   │       ├── v020_reference_graph_ppo/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261126_p0_dev/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── audit_p0.py  无GroupFlow参考初值的候选oracle、动作收益和多搜索种子P0审计
│   │   │       │   ├── cases.py  合成输入和内部训练初值适配
│   │   │       │   ├── runtime.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v022_structural_actor_ppo/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_p0d_dev/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── audit_p0d.py  固定LP比较raw、旧Actor和结构观测新Actor的P0D审计
│   │   │       │   ├── guide.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── observation.py  v3菜单结构Actor观测、v2迁移和raw边际奖励
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v023_rank_supervised_actor_ppo/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_rank_supervised_dev/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── audit_p0e.py  固定LP比较raw、旧Actor、排序监督Actor和监督后PPO的P0E审计
│   │   │       │   ├── collect.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── finetune_ppo.py  从排序监督Actor继续raw边际PPO微调
│   │   │       │   ├── labels.py  参考扰动菜单的候选分层选择和真实post-sizing标签
│   │   │       │   ├── ranking.py  pairwise/listwise Actor梯度、更新和排序验证指标
│   │   │       │   └── train_ranker.py  按内部验证菜单选择post-sizing排序监督检查点
│   │   │       ├── v024_cross_menu_ranker/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_cross_menu_dev/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── audit_p0f.py  固定LP比较raw、局部Actor、跨菜单1/2名额和混合入围的P0F审计
│   │   │       │   ├── cross_ranking.py  同题跨菜单候选标签、训练和排序验证指标
│   │   │       │   ├── environment.py  拓扑候选、原始布局与策略观测提取
│   │   │       │   ├── guide.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── train_cross.py  跨菜单pairwise/listwise Actor训练和检查点选择
│   │   │       ├── v028_cache_oracle/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_cache_oracle/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── audit_p0i.py  固定搜索图的32候选sampled oracle覆盖审计
│   │   │       │   └── basket.py  raw/Actor/动作来源/深度/分位确定性候选入篮
│   │   │       ├── v029_tail_supervision/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_tail_supervision/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── audit_p0j.py  raw、直接Actor及尾部恢复模型的固定LP审计
│   │   │       │   ├── collect_tail.py  训练与验证尾部候选标签采集入口
│   │   │       │   ├── guide.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── tail_data.py  完整raw缓存分位候选及真实post-sizing标签
│   │   │       │   ├── tail_ranking.py  保留全缓存raw排名的硬负样本pairwise训练
│   │   │       │   ├── tail_value.py  显式全缓存raw排名恢复评分与校准分类器
│   │   │       │   ├── train_tail.py  尾部硬负样本Actor训练和验证选择
│   │   │       │   ├── train_tail_classifier.py  尾部恢复概率训练与阈值校准
│   │   │       │   └── train_tail_value.py  尾部恢复评分拟合和独立验证
│   │   │       ├── v030_control_baselines/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_equal_lp_controls/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   └── audit_p0k.py  等实际LP的raw优先、随机拓扑与纯尺寸控制审计
│   │   │       ├── v032_context_ranker/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_context_ranker/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── REFERENCE_NOTES.md  该主题的协议、来源、实施及复现说明
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── audit_p0m.py  raw、Actor、线性和上下文神经候选恢复对照
│   │   │       │   ├── guide.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── ranker.py  候选上下文神经MLP、排序训练和验证指标
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v033_replay_q/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_replay_q/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── audit_p0n.py  raw、Q最终名额与Q控制图搜索固定LP审计
│   │   │       │   ├── collect.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── features.py  允许输入与精评前原始拓扑的显式质量特征
│   │   │       │   ├── q_model.py  候选Q网络、replay、目标网络和Bellman训练
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   ├── train.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── trajectory.py  连续局部搜索邻居精评、即时奖励和状态转移
│   │   │       ├── v034_groupflow_scale/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261124_groupflow_scale/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   └── audit_p0o.py  GroupFlow初值、固定尺寸及拓扑/Q搜索的等LP放大对照
│   │   │       ├── v039_relational_lookahead/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── p0t_full_20261125/
│   │   │       │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   │   └── p0t.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   ├── p0t_full_secondseed_20261125/
│   │   │       │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   │   └── p0t.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   └── p0t_full_thirdseed_20261125/
│   │   │       │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │       └── p0t.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── REFERENCE_NOTES.md  该主题的协议、来源、实施及复现说明
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit_p0t.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── collect.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── collect_actual.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── environment.py  拓扑候选、原始布局与策略观测提取
│   │   │       │   ├── features.py  允许输入与精评前原始拓扑的显式质量特征
│   │   │       │   ├── operators.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── portfolio.py  残余软约束候选组合的内部研究
│   │   │       │   ├── q_model.py  候选Q网络、replay、目标网络和Bellman训练
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v040_hypergraph_ga_rl/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── p0u_final_pilot_20261125/
│   │   │       │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   │   └── p0u.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   └── p0u_final_secondseed_20261125/
│   │   │       │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │       └── p0u.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── REFERENCE_NOTES.md  该主题的协议、来源、实施及复现说明
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit_p0u.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── genome.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── hypergraph.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v041_semantic_ga_ppo/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── p0u_final_pilot_20261125/
│   │   │       │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   │   └── p0u.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   ├── p0u_final_secondseed_20261125/
│   │   │       │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   │   └── p0u.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   ├── p0u_parent_policy_seed1_20261125/
│   │   │       │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   │   └── p0u.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   └── p0u_parent_policy_seed2_20261125/
│   │   │       │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │       └── p0u.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── REFERENCE_NOTES.md  该主题的协议、来源、实施及复现说明
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit_p0u.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── genome.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── hypergraph.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v042_sizing_aware_accept_reject/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── p0v_population_pilot_20261125/
│   │   │       │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   │   └── p0u.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   └── p0v_population_threshold0_20261125/
│   │   │       │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │       └── p0u.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── REFERENCE_NOTES.md  该主题的协议、来源、实施及复现说明
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit_p0u.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── genome.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── hypergraph.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── policy.py  CPU策略、观测版本与旧权重迁移
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v043_action_attention_refinement/
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── REFERENCE_NOTES.md  该主题的协议、来源、实施及复现说明
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit_p0w.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── cbl.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── policy.py  CPU策略、观测版本与旧权重迁移
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v044_finalist_selector/
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── REFERENCE_NOTES.md  该主题的协议、来源、实施及复现说明
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit_p0x.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── collect.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── collect_archive.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       │   ├── selector.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v047_rl_proposal_ga/
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit_p0aa.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v048_operator_q/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261125_internal_36/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_relabel/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_runtime_recheck/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_training/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261125_unseen_scales_36/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── audit.py  同初值的调度消融与旧 ECBL 搜索对照
│   │   │       │   ├── cases.py  受审计内部原始分片与 GroupFlow 初值
│   │   │       │   ├── moves.py  实际矩形的扫描线落位、交换、线长和软违反评分
│   │   │       │   ├── policy.py  掩码算子价值网络及冻结权重加载
│   │   │       │   ├── rewards.py  用训练分片参考尺度重算已采集的奖励
│   │   │       │   ├── search.py  固定 room LP 起点、邻域预算、状态转移及调度消融
│   │   │       │   └── train.py  全可用邻域反事实回放与拟合 Q
│   │   │       ├── v049_axis_slack_q/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261125_internal_36/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261125_training/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── audit.py  同初值固定顺序、一步模型及多步 Q 消融
│   │   │       │   ├── cases.py  内部审计分片及冻结 v020 合法初值
│   │   │       │   ├── lp.py  单轴位置、共享尺寸与线长的稀疏 LP
│   │   │       │   ├── policy.py  横纵轴对称特征和拟合动作价值
│   │   │       │   ├── search.py  单轴动作掩码、硬约束与参考无关质量验收
│   │   │       │   └── train.py  真实训练目标的反事实转移与离线拟合 Q
│   │   │       ├── v050_residual_contacts/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261125_internal_36/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261125_unseen_24/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── audit.py  同 v020 初值下单独修复和 v039 后续修复的配对
│   │   │       │   └── search.py  贴边与分组接触面的自由区间、单块和双块重插入
│   │   │       ├── v051_v020_operator_q_finetune/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261125_internal_24/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_internal_24_rerun/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_training/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261125_unseen_24/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── CHECKPOINTS.json  v020、父 Q、参考尺度与微调 Q 的角色和指纹
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  48 题内部证据与不替换 v040 默认入口的决定
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit.py  v020、v048 父策略与 v051 微调策略的同初值配对
│   │   │       │   └── train.py  从 v048 已选 Q 继续训练 v020 六邻域反事实转移
│   │   │       ├── v052_legalize_topology_geometry_ab/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261125_internal_12/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_internal_24/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_internal_24_fastA/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261125_smoke/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  最终几何选择、近等时预算与暂缓拓扑集成的决定
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── audit.py  相同合法化/拓扑输入上的 v020 与 v048+v050 几何 A/B
│   │   │       │   └── pipeline.py  Transformer 仅合法化、ECBL 拓扑筛选及两套最终几何器
│   │   │       ├── v053_topology_a_ranker/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261125_fresh_validation/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_training_conservative/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_training_holdout/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261125_training_unanchored_failure/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  自建 MLP top-1 回退与 oracle 空间分析
│   │   │       │   ├── SELECTION.json  自建排序器不采用并转向 v054 的决定
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── collection.py  自建 v011 拓扑候选池与 A 最终 Cost 标签采集
│   │   │       │   ├── evaluate.py  自建排序器的新训练分片 holdout 评价
│   │   │       │   ├── ranker.py  未复用已有 RL 的残差 MLP、线性模型和根安全门失败基线
│   │   │       │   └── train.py  自建拓扑 A-Cost 排序器训练与冻结验证
│   │   │       ├── v054_context_a_ranker/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261125_training/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261125_training_holdout_rerun/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261126_holdout_1024/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261126_training_1024/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   │       │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  1024 beam + context2 集成候选、复用关系与未公开验收边界
│   │   │       │   ├── __init__.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── collection.py  复用 CrossMenuEnvironment 与 45 维 Actor 特征，以 A Cost 标注拓扑候选
│   │   │       │   ├── evaluate.py  冻结 holdout 上的原 ContextRanker 离线与端到端评价
│   │   │       │   └── train.py  复用 v032 ContextRanker 和 raw 安全槽，在 1024 beam 上训练 A-Cost 排序
│   │   │       ├── v055_topology_a_q/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261126_internal_24/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261126_training/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261126_unseen_24/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── audit.py  同合法化初值、等预算调度对照和 A 耗时计入
│   │   │       │   ├── cases.py  冻结 Transformer 合法化输出及内部数据审计
│   │   │       │   ├── policy.py  训练动作支持掩码和有限步拟合 Q
│   │   │       │   ├── search.py  ECBL 前沿调度和拓扑候选在 A 后的验收
│   │   │       │   └── train.py  反事实拓扑展开和真实 A 回报拟合
│   │   │       ├── v056_topology_rollout_q/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261126_holdout_48/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261126_training/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── policy.py  CPU策略、观测版本与旧权重迁移
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v057_shared_geometry_budget/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261126_internal_48/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261126_profile_24/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── profile.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v058_measured_geometry_budget/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261126_internal_48/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v059_contact_a_oracle/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261126_analysis/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261126_pilot_24/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── 20261126_train_288/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261126_validation_96/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── analyze.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── collect.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v060_contact_a_ranker/
│   │   │       │   ├── runs/
│   │   │       │   │   ├── 20261126_train_curve/
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   └── 20261126_validation_96/
│   │   │       │   │       ├── gate_ablation.json  具名实验、审计或性能证据与指纹
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── evaluate.py  该模块对应的数据、模型或几何实现
│   │   │       │   ├── policy.py  CPU策略、观测版本与旧权重迁移
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v061_uncapped_topology/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261126_internal_48/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v062_wide_uncapped_topology/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261126_large_12/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   └── audit.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v063_public_uncapped_topology/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v064_four_step_shortlist/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261126_internal48_cache12/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   ├── audit.py  该模块对应的数据、模型或几何实现
│   │   │       │   └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   │       ├── v065_four_step_a_ranker/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261126_train24_val48/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   └── train.py  该模块对应的数据、模型或几何实现
│   │   │       ├── v066_ranker_scale/
│   │   │       │   ├── runs/
│   │   │       │   │   └── 20261126_train72_val48/
│   │   │       │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       │   └── curve.py  该模块对应的数据、模型或几何实现
│   │   │       └── v067_ecbl_room_q/
│   │   │           ├── checkpoints/
│   │   │           │   └── larger12.npz  v160 使用的冻结 ECBL 策略权重，最多尝试 12 次
│   │   │           ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │           ├── TRAINING.json  训练和开发配置、冻结权重指纹、去重内部验证结果
│   │   │           ├── collect.py  在审计后的内部数据上采集 v159 合法初值和求解耗时
│   │   │           ├── data.py  复核分片和样例身份，生成仅用于训练的布局扰动
│   │   │           ├── evaluate.py  固定 v159 初值，对照等预算规则和学习策略
│   │   │           ├── policy.py  有限步数拟合 Q、动作掩码和权重读写
│   │   │           ├── rooms.py  从 ECBL 墙图生成局部动作，求解房间内偏移
│   │   │           ├── search.py  逐次选择未尝试动作，复核合法性和质量界
│   │   │           └── train.py  在内部训练初值上执行候选动作并拟合各步价值
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   ├── model.py  神经网络架构和预测头
│   │   ├── requirements-geometry.txt  独立几何后端和合成检查的固定依赖
│   │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   └── train.py  该模块对应的数据、模型或几何实现
│   └── README.md  目录入口、文件级介绍与修改位置
├── model_test/
│   ├── a100/
│   │   ├── a100_20261202_222144/
│   │   │   ├── ENVIRONMENT_INVALIDATED.json  具名实验、审计或性能证据与指纹
│   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   ├── failure.json  具名实验、审计或性能证据与指纹
│   │   │   ├── monitor.json  具名实验、审计或性能证据与指纹
│   │   │   └── run_a100_original.py  该模块对应的数据、模型或几何实现
│   │   └── a100_20261202_222752/
│   │       ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │       ├── comparison.json  具名实验、审计或性能证据与指纹
│   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │       ├── monitor.json  具名实验、审计或性能证据与指纹
│   │       ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │       ├── protocol_audit.json  具名实验、审计或性能证据与指纹
│   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   ├── acceleration/
│   │   ├── a100/
│   │   │   └── speed_20261203_221227/
│   │   │       ├── ADOPTION.json  具名实验、审计或性能证据与指纹
│   │   │       ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       ├── comparison.json  具名实验、审计或性能证据与指纹
│   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       ├── initialization_audit.json  具名实验、审计或性能证据与指纹
│   │   │       ├── monitor.json  具名实验、审计或性能证据与指纹
│   │   │       ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   ├── baseline_v050/
│   │   │   └── a100/
│   │   │       └── speed_20261203_221227/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── compiled_v057/
│   │   │   └── a100/
│   │   │       └── speed_20261203_221227/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   └── README.md  目录入口、文件级介绍与修改位置
│   ├── batches/
│   │   └── 20261202_220206/
│   │       ├── casewise_vs_v020.json  具名实验、审计或性能证据与指纹
│   │       ├── comparison.csv  具名实验或官方参考的逐例表
│   │       ├── comparison.json  具名实验、审计或性能证据与指纹
│   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │       ├── per_case_comparison.csv  具名实验或官方参考的逐例表
│   │       ├── resume.json  具名实验、审计或性能证据与指纹
│   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   ├── final_v020/
│   │   ├── a100/
│   │   │   ├── a100_20261202_222144/
│   │   │   │   └── round_1/
│   │   │   │       ├── run/
│   │   │   │       │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │       │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │       ├── scores/
│   │   │   │       │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │   │       │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │   │       └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │   └── a100_20261202_222752/
│   │   │       ├── round_1/
│   │   │       │   ├── run/
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── scores/
│   │   │       │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       ├── round_2/
│   │   │       │   ├── run/
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── scores/
│   │   │       │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       └── round_3/
│   │   │           ├── run/
│   │   │           │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           ├── scores/
│   │   │           │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   ├── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   ├── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   ├── initial_v048/
│   │   ├── a100/
│   │   │   ├── a100_20261202_222144/
│   │   │   │   └── round_1/
│   │   │   │       ├── run/
│   │   │   │       │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │       │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │       ├── scores/
│   │   │   │       │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │   │       │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │   │       └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │   └── a100_20261202_222752/
│   │   │       ├── round_1/
│   │   │       │   ├── run/
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── scores/
│   │   │       │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       ├── round_2/
│   │   │       │   ├── run/
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── scores/
│   │   │       │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       └── round_3/
│   │   │           ├── run/
│   │   │           │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           ├── scores/
│   │   │           │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   ├── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   ├── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   ├── initial_v049/
│   │   ├── a100/
│   │   │   ├── a100_20261202_222144/
│   │   │   │   └── round_1/
│   │   │   │       ├── run/
│   │   │   │       │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │       └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │   └── a100_20261202_222752/
│   │   │       ├── round_1/
│   │   │       │   ├── run/
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── scores/
│   │   │       │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       ├── round_2/
│   │   │       │   ├── run/
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── scores/
│   │   │       │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       └── round_3/
│   │   │           ├── run/
│   │   │           │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           ├── scores/
│   │   │           │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   ├── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   ├── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   ├── initial_v050/
│   │   ├── a100/
│   │   │   └── a100_20261202_222752/
│   │   │       ├── round_1/
│   │   │       │   ├── run/
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── scores/
│   │   │       │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       ├── round_2/
│   │   │       │   ├── run/
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── scores/
│   │   │       │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       └── round_3/
│   │   │           ├── run/
│   │   │           │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           ├── scores/
│   │   │           │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── MODEL.json  源码/校准/权重指纹及冻结状态
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   ├── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   ├── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   ├── loop_opt/
│   │   ├── a100/
│   │   │   ├── final_loop_20261204_001813/
│   │   │   │   ├── ADOPTION.json  具名实验、审计或性能证据与指纹
│   │   │   │   ├── FORMULA_TERMS.json  具名实验、审计或性能证据与指纹
│   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   ├── SOURCE_AUDIT.json  具名实验、审计或性能证据与指纹
│   │   │   │   ├── comparison.json  具名实验、审计或性能证据与指纹
│   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   ├── initialization.json  具名实验、审计或性能证据与指纹
│   │   │   │   ├── monitor.json  具名实验、审计或性能证据与指纹
│   │   │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   └── loop_20261203_232459/
│   │   │       ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       ├── comparison.json  具名实验、审计或性能证据与指纹
│   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       ├── monitor.json  具名实验、审计或性能证据与指纹
│   │   │       ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   ├── baseline_v057/
│   │   │   └── a100/
│   │   │       ├── final_loop_20261204_001813/
│   │   │       │   ├── round_1/
│   │   │       │   │   ├── estimated_final/
│   │   │       │   │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   ├── run/
│   │   │       │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── scores/
│   │   │       │   │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── round_2/
│   │   │       │   │   ├── estimated_final/
│   │   │       │   │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   ├── run/
│   │   │       │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── scores/
│   │   │       │   │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       │   └── round_3/
│   │   │       │       ├── estimated_final/
│   │   │       │       │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │       │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │       │       ├── run/
│   │   │       │       │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │       │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │       ├── scores/
│   │   │       │       │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │       │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │       └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       └── loop_20261203_232459/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── final_candidate/
│   │   │   └── a100/
│   │   │       └── final_loop_20261204_001813/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── internal_evidence/
│   │   │   ├── confidence_cycle.json  具名实验、审计或性能证据与指纹
│   │   │   ├── confidence_endpoints.json  具名实验、审计或性能证据与指纹
│   │   │   ├── final_internal.json  具名实验、审计或性能证据与指纹
│   │   │   ├── fresh_confirmation.json  具名实验、审计或性能证据与指纹
│   │   │   ├── geometry_cycle.json  具名实验、审计或性能证据与指纹
│   │   │   ├── holdout_1.json  具名实验、审计或性能证据与指纹
│   │   │   ├── holdout_2.json  具名实验、审计或性能证据与指纹
│   │   │   ├── iteration_cycle.json  具名实验、审计或性能证据与指纹
│   │   │   ├── network.json  具名实验、审计或性能证据与指纹
│   │   │   ├── network_graph.json  具名实验、审计或性能证据与指纹
│   │   │   ├── network_typed.json  具名实验、审计或性能证据与指纹
│   │   │   ├── network_unfrozen.json  具名实验、审计或性能证据与指纹
│   │   │   ├── network_unfrozen_warm.json  具名实验、审计或性能证据与指纹
│   │   │   ├── release_confirmation.json  具名实验、审计或性能证据与指纹
│   │   │   ├── screen_1.json  具名实验、审计或性能证据与指纹
│   │   │   ├── screen_2.json  具名实验、审计或性能证据与指纹
│   │   │   ├── screen_3.json  具名实验、审计或性能证据与指纹
│   │   │   ├── seed_cycle.json  具名实验、审计或性能证据与指纹
│   │   │   └── terminal_cycle.json  具名实验、审计或性能证据与指纹
│   │   ├── optimized_v073/
│   │   │   └── a100/
│   │   │       └── loop_20261203_232459/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── reference_v073/
│   │   │   └── a100/
│   │   │       └── final_loop_20261204_001813/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── FINAL_SELECTION.json  具名实验、审计或性能证据与指纹
│   │   ├── GOAL.md  该主题的协议、来源、实施及复现说明
│   │   ├── INTERNAL_OVERLAP_AUDIT.json  具名实验、审计或性能证据与指纹
│   │   ├── INTERNAL_PROGRESS.json  具名实验、审计或性能证据与指纹
│   │   ├── INTERNAL_RESULTS.md  该主题的协议、来源、实施及复现说明
│   │   ├── METHOD.md  完整输入输出、算法实现与验收口径
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   ├── SETUP_FAILURES.json  具名实验、审计或性能证据与指纹
│   │   ├── bench_network.py  该模块对应的数据、模型或几何实现
│   │   ├── export_internal.py  该模块对应的数据、模型或几何实现
│   │   ├── init_audit.py  该模块对应的数据、模型或几何实现
│   │   ├── internal.py  该模块对应的数据、模型或几何实现
│   │   ├── internal_fresh.py  该模块对应的数据、模型或几何实现
│   │   ├── run_final.py  该模块对应的数据、模型或几何实现
│   │   ├── run_official.py  该模块对应的数据、模型或几何实现
│   │   ├── summarize.py  该模块对应的数据、模型或几何实现
│   │   └── summarize_final.py  该模块对应的数据、模型或几何实现
│   ├── speed_floor/
│   │   ├── a100/
│   │   │   └── speed_floor_20261204_165800/
│   │   │       ├── ADOPTION.json  具名实验、审计或性能证据与指纹
│   │   │       ├── FORMULA_TERMS.json  具名实验、审计或性能证据与指纹
│   │   │       ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       ├── SOURCE_AUDIT.json  具名实验、审计或性能证据与指纹
│   │   │       ├── comparison.json  具名实验、审计或性能证据与指纹
│   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       ├── initialization.json  具名实验、审计或性能证据与指纹
│   │   │       ├── monitor.json  具名实验、审计或性能证据与指纹
│   │   │       ├── partial.json  具名实验、审计或性能证据与指纹
│   │   │       ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   ├── baseline_v057/
│   │   │   └── a100/
│   │   │       └── speed_floor_20261204_165800/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── candidate_v156/
│   │   │   └── a100/
│   │   │       └── speed_floor_20261204_165800/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── internal_evidence/
│   │   │   ├── cache_audit.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── combined_screen.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── combined_screen.json  具名实验、审计或性能证据与指纹
│   │   │   ├── early_exit_screen.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── early_exit_screen.json  具名实验、审计或性能证据与指纹
│   │   │   ├── exact_gate_screen.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── exact_gate_screen.json  具名实验、审计或性能证据与指纹
│   │   │   ├── exact_saturation_screen.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── exact_saturation_screen.json  具名实验、审计或性能证据与指纹
│   │   │   ├── expanded120.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── expanded120.json  具名实验、审计或性能证据与指纹
│   │   │   ├── feasibility_screen.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── feasibility_screen.json  具名实验、审计或性能证据与指纹
│   │   │   ├── formal_init.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── fp16_screen.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── fp16_screen.json  具名实验、审计或性能证据与指纹
│   │   │   ├── fresh72.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── fresh72.json  具名实验、审计或性能证据与指纹
│   │   │   ├── lbfgs_memory_screen.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── lbfgs_memory_screen.json  具名实验、审计或性能证据与指纹
│   │   │   ├── operator_fp32.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── operator_fp32.json  具名实验、审计或性能证据与指纹
│   │   │   ├── precision_screen.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── profile_v124.json  具名实验、审计或性能证据与指纹
│   │   │   ├── restart_screen.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── restart_screen.json  具名实验、审计或性能证据与指纹
│   │   │   ├── sequential_screen.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── sequential_screen.json  具名实验、审计或性能证据与指纹
│   │   │   ├── single_quality_screen.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── single_quality_screen.json  具名实验、审计或性能证据与指纹
│   │   │   ├── speed_floor_20261204_165800.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── tf32_isolated.exit.json  具名实验、审计或性能证据与指纹
│   │   │   └── tf32_isolated.json  具名实验、审计或性能证据与指纹
│   │   ├── reference_v124/
│   │   │   └── a100/
│   │   │       └── speed_floor_20261204_165800/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   ├── CACHE_AUDIT.json  首次编译及后续缓存命中、构造耗时
│   │   ├── DRIVER_PARITY.json  优化器驱动的数值与迭代一致性记录
│   │   ├── INTERNAL_RESULTS.md  该主题的协议、来源、实施及复现说明
│   │   ├── INTERNAL_SELECTION_PLAN.json  新内部样本排除清单与事前选型规则
│   │   ├── INTERNAL_SUMMARY.json  具名实验、审计或性能证据与指纹
│   │   ├── METHOD.md  完整输入输出、算法实现与验收口径
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   ├── SETUP_FAILURES.json  具名实验、审计或性能证据与指纹
│   │   ├── cache_audit.py  首次缓存创建与后续新进程初始化审计
│   │   ├── check_driver.py  有界二次函数上的优化器ABI逐位对照
│   │   ├── export_internal.py  该模块对应的数据、模型或几何实现
│   │   ├── init_audit.py  该模块对应的数据、模型或几何实现
│   │   ├── internal.py  该模块对应的数据、模型或几何实现
│   │   ├── job.py  单GPU后台任务、资源日志与明确退出状态
│   │   ├── profile_internal.py  该模块对应的数据、模型或几何实现
│   │   ├── run_a100.py  该模块对应的数据、模型或几何实现
│   │   └── summarize.py  该模块对应的数据、模型或几何实现
│   ├── target35/
│   │   ├── a100/
│   │   │   └── target35_20261204_133323/
│   │   │       ├── ADOPTION.json  具名实验、审计或性能证据与指纹
│   │   │       ├── FORMULA_TERMS.json  具名实验、审计或性能证据与指纹
│   │   │       ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       ├── SOURCE_AUDIT.json  具名实验、审计或性能证据与指纹
│   │   │       ├── comparison.json  具名实验、审计或性能证据与指纹
│   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       ├── initialization.json  具名实验、审计或性能证据与指纹
│   │   │       ├── monitor.json  具名实验、审计或性能证据与指纹
│   │   │       ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   ├── baseline_v057/
│   │   │   └── a100/
│   │   │       └── target35_20261204_133323/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── candidate_v124/
│   │   │   └── a100/
│   │   │       └── target35_20261204_133323/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── internal_evidence/
│   │   │   ├── backend_screen.json  具名实验、审计或性能证据与指纹
│   │   │   ├── fresh120.driver.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── fresh120_uniform.driver.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── fresh120_uniform.json  具名实验、审计或性能证据与指纹
│   │   │   ├── geometry_screen.driver.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── geometry_screen.json  具名实验、审计或性能证据与指纹
│   │   │   ├── independent72.driver.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── independent72.json  具名实验、审计或性能证据与指纹
│   │   │   ├── iteration_screen.json  具名实验、审计或性能证据与指纹
│   │   │   ├── profile.json  具名实验、审计或性能证据与指纹
│   │   │   ├── projection_screen.json  具名实验、审计或性能证据与指纹
│   │   │   ├── qp120_replay.driver.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── qp120_replay.json  具名实验、审计或性能证据与指纹
│   │   │   ├── residual_screen.driver.exit.json  具名实验、审计或性能证据与指纹
│   │   │   ├── residual_screen.json  具名实验、审计或性能证据与指纹
│   │   │   ├── restart_screen.json  具名实验、审计或性能证据与指纹
│   │   │   └── target35_20261204_133323.driver.exit.json  具名实验、审计或性能证据与指纹
│   │   ├── reference_v073/
│   │   │   └── a100/
│   │   │       └── target35_20261204_133323/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── BACKEND_ENV.json  具名实验、审计或性能证据与指纹
│   │   ├── BACKEND_ENV_VALIDATED.json  具名实验、审计或性能证据与指纹
│   │   ├── INTERNAL_RESULTS.md  该主题的协议、来源、实施及复现说明
│   │   ├── INTERNAL_SUMMARY.json  具名实验、审计或性能证据与指纹
│   │   ├── METHOD.md  完整输入输出、算法实现与验收口径
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   ├── SETUP_FAILURES.json  具名实验、审计或性能证据与指纹
│   │   ├── check_backend.py  该模块对应的数据、模型或几何实现
│   │   ├── environment-clarabel011.txt  对应运行环境的固定依赖
│   │   ├── export_internal.py  该模块对应的数据、模型或几何实现
│   │   ├── init_audit.py  该模块对应的数据、模型或几何实现
│   │   ├── internal.py  该模块对应的数据、模型或几何实现
│   │   ├── profile_internal.py  该模块对应的数据、模型或几何实现
│   │   ├── run_a100.py  该模块对应的数据、模型或几何实现
│   │   └── summarize.py  该模块对应的数据、模型或几何实现
│   ├── timing_reference/
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── alpha_top5.csv  具名实验或官方参考的逐例表
│   │   ├── estimated_final_medians.csv  具名实验或官方参考的逐例表
│   │   ├── score_scenarios.py  该模块对应的数据、模型或几何实现
│   │   └── sources.json  具名实验、审计或性能证据与指纹
│   ├── v159_v160_a100/
│   │   ├── a100/
│   │   │   ├── v159_20261216_141615/
│   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   ├── SOURCE_AUDIT.json  具名实验、审计或性能证据与指纹
│   │   │   │   ├── TIME_FACTORS.json  具名实验、审计或性能证据与指纹
│   │   │   │   ├── comparison.json  具名实验、审计或性能证据与指纹
│   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   ├── initialization.json  具名实验、审计或性能证据与指纹
│   │   │   │   ├── monitor.json  具名实验、审计或性能证据与指纹
│   │   │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   └── v160_20261216_matched/
│   │   │       ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │       ├── SOURCE_AUDIT.json  具名实验、审计或性能证据与指纹
│   │   │       ├── TIME_FACTORS.json  具名实验、审计或性能证据与指纹
│   │   │       ├── comparison.json  具名实验、审计或性能证据与指纹
│   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       ├── initialization.json  具名实验、审计或性能证据与指纹
│   │   │       ├── monitor.json  具名实验、审计或性能证据与指纹
│   │   │       ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   ├── baseline_v057/
│   │   │   └── a100/
│   │   │       └── v159_20261216_141615/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── candidate_v159/
│   │   │   └── a100/
│   │   │       └── v159_20261216_141615/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── candidate_v160/
│   │   │   └── a100/
│   │   │       └── v160_20261216_matched/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── reference_v156/
│   │   │   └── a100/
│   │   │       ├── v159_20261216_141615/
│   │   │       │   ├── round_1/
│   │   │       │   │   ├── estimated_final/
│   │   │       │   │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   ├── run/
│   │   │       │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── scores/
│   │   │       │   │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       │   ├── round_2/
│   │   │       │   │   ├── estimated_final/
│   │   │       │   │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │       │   │   ├── run/
│   │   │       │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   │   ├── scores/
│   │   │       │   │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │   │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │   │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       │   └── round_3/
│   │   │       │       ├── estimated_final/
│   │   │       │       │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │       │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │       │       ├── run/
│   │   │       │       │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │       │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │       ├── scores/
│   │   │       │       │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │       │       │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │       │       └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │       └── v160_20261216_matched/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── reference_v159/
│   │   │   └── a100/
│   │   │       └── v160_20261216_matched/
│   │   │           ├── round_1/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           ├── round_2/
│   │   │           │   ├── estimated_final/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │           │   ├── run/
│   │   │           │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │           │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │           │   ├── scores/
│   │   │           │   │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │           │   │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │           │   └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   │           └── round_3/
│   │   │               ├── estimated_final/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── scenarios.json  具名实验、审计或性能证据与指纹
│   │   │               ├── run/
│   │   │               │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │               │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │               ├── scores/
│   │   │               │   ├── per_case.csv  逐例绝对指标、参考值、时间与权重
│   │   │               │   └── score_breakdown.json  官方公式各项、计时、来源与贡献
│   │   │               └── evaluation_config.json  具名实验、审计或性能证据与指纹
│   │   ├── .gitignore  数据、权重和完整输出的忽略规则
│   │   ├── ASSET_PROVENANCE.json  具名实验、审计或性能证据与指纹
│   │   ├── HARDWARE.json  具名实验、审计或性能证据与指纹
│   │   ├── PLAN.json  具名实验、审计或性能证据与指纹
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── RESULTS.json  具名实验、审计或性能证据与指纹
│   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   ├── init_audit.py  该模块对应的数据、模型或几何实现
│   │   ├── job.py  单GPU后台任务、资源日志与明确退出状态
│   │   ├── run_a100.py  该模块对应的数据、模型或几何实现
│   │   └── summarize.py  该模块对应的数据、模型或几何实现
│   ├── .gitattributes  归档源、证据、校准和时间表的字节保护
│   ├── .gitignore  数据、权重和完整输出的忽略规则
│   ├── CPU_ARCHIVE_20261202.md  该主题的协议、来源、实施及复现说明
│   ├── README.md  目录入口、文件级介绍与修改位置
│   ├── casewise_vs_v020.json  具名实验、审计或性能证据与指纹
│   ├── comparison.csv  具名实验或官方参考的逐例表
│   ├── comparison.json  具名实验、审计或性能证据与指纹
│   ├── per_case_comparison.csv  具名实验或官方参考的逐例表
│   ├── repository_state.json  具名实验、审计或性能证据与指纹
│   ├── repository_state_a100.json  具名实验、审计或性能证据与指纹
│   ├── run_a100.py  该模块对应的数据、模型或几何实现
│   ├── run_acceleration_a100.py  该模块对应的数据、模型或几何实现
│   ├── run_comparison.py  该模块对应的数据、模型或几何实现
│   ├── summarize_a100.py  该模块对应的数据、模型或几何实现
│   └── summarize_acceleration.py  该模块对应的数据、模型或几何实现
├── scripts/
│   ├── ablate_deferred_quality.py  相同拓扑缓存与固定LP/尺寸次数的质量预测隔离复核
│   ├── analyze_work_control.py  多种子配对成本与按原始题聚类的bootstrap统计
│   ├── audit_calibrated_selection.py  历史冻结布局的最终选择错序复核
│   ├── audit_data_split.py  原始样本级重复/共享几何及公开重合审计
│   ├── audit_ppo.py  冻结策略、梯度、动作分布与等预算随机对照的内部审计
│   ├── benchmark_bounded_quality.py  校准原始评分与有界质量预测的配对内部对照
│   ├── benchmark_budgeted_quality.py  旧入口、预算调度及预算预测的重复限时比较
│   ├── benchmark_calibrated_quality.py  目标校准与优化后预测的四组同预算内部对照
│   ├── benchmark_deferred_quality.py  原始前沿搜索后预测入围的配对内部对照
│   ├── benchmark_graph_advantage.py  新题比较原Actor、关闭Actor及两轮同职责重训权重
│   ├── benchmark_graph_ppo.py  原推理实现内比较旧Actor、关闭Actor及重训拓扑Actor
│   ├── benchmark_guided_topology.py  原8/64候选与拓扑快筛的同预算内部对照
│   ├── benchmark_holdout.py  干净内部原始任务与显式变体的完整求解比较
│   ├── benchmark_selection_ppo.py  新PPO、监督热启动及原始排序的实际等LP布局对照
│   ├── benchmark_soft_observation.py  旧新PPO同初值、预算和种子的内部布局效果对照
│   ├── benchmark_work_control.py  固定拓扑、无Actor和Actor搜索的等实际LP多题对照
│   ├── collect_budgeted_quality.py  完整拓扑、原始几何及1/2/4/8/16次LP前缀采集
│   ├── collect_post_sizing_quality.py  精评前观测与真实拓扑尺寸优化结果采集
│   ├── collect_selection_ppo.py  全候选真实LP结果和无未来标签输入的选择PPO训练表
│   ├── compare_selection_previous.py  补齐v017与原v032的同初值同实际工作量直接对照
│   ├── evaluate_selection_ppo.py  训练内选权重后独立对照原始、随机、监督与PPO选择
│   ├── experiment_store.py  归档指纹、不可变版本和结果索引
│   ├── fit_bounded_post_quality.py  训练整题留出选择有界树预测及分歧惩罚
│   ├── fit_budgeted_quality.py  按完整训练题选择预算条件树模型并独立验证
│   ├── fit_layout_quality_references.py  允许输入的参考尺度拟合与干净内部验证误差
│   ├── fit_post_sizing_quality.py  完整训练题分组的优化后预测和入围遗憾选择
│   ├── fit_quality_proxies.py  3000训练例双代理拟合、1024内部例只验证
│   ├── plot_soft_observation.py  配对布局的最大改善、最大回退与大规模图示
│   ├── run_ppo.py  一键运行PPO演示或两阶段训练并生成结果摘要
│   ├── score_report.py  按固定官方Alpha历史时间表重算各指标
│   ├── summarize_graph_retraining.py  核验物理工作量及源指纹，汇总模型与公开前冻结决定
│   ├── summarize_selection_ppo.py  真实几何监督、PPO交互及成对布局的完整性汇总
│   ├── test_optimizer.py  统一官方输入、完整solve计时和坐标重评分
│   └── update_file_inventory.py  根据Git维护README的每文件目录树
├── tests/
│   ├── test_action_attention_refinement.py  对应算法与接口的自动检查
│   ├── test_annealed_sizing.py  对应算法与接口的自动检查
│   ├── test_axis_slack_q.py  对应算法与接口的自动检查
│   ├── test_bounded_quality.py  对应算法与接口的自动检查
│   ├── test_budgeted_guided.py  对应算法与接口的自动检查
│   ├── test_cache_oracle.py  对应算法与接口的自动检查
│   ├── test_calibrated_quality.py  对应算法与接口的自动检查
│   ├── test_contact_a_oracle.py  对应算法与接口的自动检查
│   ├── test_context_ranker.py  对应算法与接口的自动检查
│   ├── test_control_baselines.py  对应算法与接口的自动检查
│   ├── test_cross_menu_ranker.py  对应算法与接口的自动检查
│   ├── test_data_split.py  对应算法与接口的自动检查
│   ├── test_deferred_quality.py  对应算法与接口的自动检查
│   ├── test_ecbl_ppo.py  对应算法与接口的自动检查
│   ├── test_ecbl_room_q.py  对应算法与接口的自动检查
│   ├── test_exact_geometry.py  对应算法与接口的自动检查
│   ├── test_experiment_store.py  对应算法与接口的自动检查
│   ├── test_final_geometry.py  对应算法与接口的自动检查
│   ├── test_finalist_selector.py  对应算法与接口的自动检查
│   ├── test_fixed_rooms.py  对应算法与接口的自动检查
│   ├── test_floorset_ppo_training.py  对应算法与接口的自动检查
│   ├── test_four_step_shortlist.py  对应算法与接口的自动检查
│   ├── test_graph_advantage.py  训练控制变量不改变期望策略梯度的精确枚举检查
│   ├── test_graph_ppo.py  对应算法与接口的自动检查
│   ├── test_groupflow.py  对应算法与接口的自动检查
│   ├── test_groupflow_scale.py  对应算法与接口的自动检查
│   ├── test_guided_topology.py  对应算法与接口的自动检查
│   ├── test_hypergraph_ga_rl.py  对应算法与接口的自动检查
│   ├── test_operator_q.py  对应算法与接口的自动检查
│   ├── test_rank_supervised_actor_ppo.py  对应算法与接口的自动检查
│   ├── test_reference_ecbl_slots.py  对应算法与接口的自动检查
│   ├── test_reference_graph_ppo.py  对应算法与接口的自动检查
│   ├── test_relational_lookahead.py  对应算法与接口的自动检查
│   ├── test_replay_q.py  对应算法与接口的自动检查
│   ├── test_residual_cone.py  对应算法与接口的自动检查
│   ├── test_residual_contacts.py  对应算法与接口的自动检查
│   ├── test_rl_geometry.py  对应算法与接口的自动检查
│   ├── test_rl_proposal_ga.py  对应算法与接口的自动检查
│   ├── test_selection_ppo.py  对应算法与接口的自动检查
│   ├── test_semantic_ga_ppo.py  对应算法与接口的自动检查
│   ├── test_shared_geometry_budget.py  对应算法与接口的自动检查
│   ├── test_sizing_aware_accept_reject.py  对应算法与接口的自动检查
│   ├── test_sizing_first.py  对应算法与接口的自动检查
│   ├── test_soft_observation.py  对应算法与接口的自动检查
│   ├── test_sparse_projection.py  对应算法与接口的自动检查
│   ├── test_structural_actor_ppo.py  对应算法与接口的自动检查
│   ├── test_tail_supervision.py  对应算法与接口的自动检查
│   ├── test_timed_contact_repair.py  对应算法与接口的自动检查
│   ├── test_topology_a_q.py  对应算法与接口的自动检查
│   ├── test_topology_a_ranker.py  对应算法与接口的自动检查
│   ├── test_topology_rollout_q.py  对应算法与接口的自动检查
│   ├── test_transformer.py  对应算法与接口的自动检查
│   ├── test_uncapped_topology.py  对应算法与接口的自动检查
│   ├── test_v020_operator_q_finetune.py  对应算法与接口的自动检查
│   └── test_work_control.py  对应算法与接口的自动检查
├── traditional/
│   ├── experiments/
│   │   ├── versions/
│   │   │   ├── v002_groupflow/
│   │   │   │   ├── runs/
│   │   │   │   │   ├── v002_groupflow__my_optimizer__cases_all100__20261121_025014_148377_seed20261011/
│   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   └── v002_groupflow__my_optimizer__cases_all100__20261123_011909_624006_seed20261011/
│   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   └── v003_groupflow_sizing/
│   │   │       ├── runs/
│   │   │       │   ├── v003_groupflow_sizing__my_optimizer__cases_0-49-99__20261123_024725_761451_seed20261011/
│   │   │       │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   ├── v003_groupflow_sizing__my_optimizer__cases_0-49-99__20261125_201359_072459_seed20261011/
│   │   │       │   │   ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │   │   ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │   │   └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       │   └── v003_groupflow_sizing__my_optimizer__cases_all100__20261125_201715_906519_seed20261011/
│   │   │       │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │       │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │       │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │       ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   ├── INDEX.md  全部正式运行及结果索引
│   │   └── README.md  目录入口、文件级介绍与修改位置
│   └── README.md  目录入口、文件级介绍与修改位置
├── .gitattributes  归档源、证据、校准和时间表的字节保护
├── .gitignore  数据、权重和完整输出的忽略规则
├── AGENTS.md  版本保护、数据隔离和单GPU工作约定
├── GUIDE.md  官方接口、环境和统一验收命令
└── README.md  目录入口、文件级介绍与修改位置
```

</details>

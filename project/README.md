# Transformer约束芯片布局

基于Intel FloorSet与ICCAD2026 Problem C，输入面积、连线、引脚和放置约束，输出原编号矩形布局。第一阶段结合关系Transformer、连续优化、锥合法化、高精度QP和共享形状搜索；第二阶段的PPO/ECBL研究及v032集成入口独立保留，上述推荐成绩对应第一阶段v020。

最终版本 **v020_refined_reference**：公开100例全部硬合法、非负且坐标重评分一致，官方本地R=1分 **1.042542**，官方Alpha历史逐例时间参考 **0.739267**，完整solve合计95.56秒。参考分不是组织方榜单，0.7尚未达到。验证数据不参与神经训练或代理拟合；长期公开选择偏差与代理风险在说明中披露。

先读[最终设计与结果](docs/FINAL_REPORT.md)，再按[运行指南](GUIDE.md)复现；代码入口见[第一阶段文件说明](ml/initial_placement/README.md)。Git只保留核心代码、复现入口、维护测试及必要测评证据；原始数据、权重和完整正式输出留在服务器课程目录。克隆后请从[最终checkpoint Release](https://github.com/xzx157/floorset-project/releases/tag/v020-checkpoint)下载匹配权重，按[安装说明](ml/initial_placement/experiments/versions/v020_refined_reference/CHECKPOINT.md)校验并放置。

第二阶段后续设计和有限样例结果见[最终说明的研究状态](docs/FINAL_REPORT.md#第二阶段的后续研究状态)；其新增协作代码和证据保留。

## 文件介绍

以下逐个列出当前版本的文件。官方根目录资料保持原样，项目改动限于project/。旧实验可从Git历史7a446fa追溯，当前不分发开发脚本和过期算法副本。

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
│   ├── GUIDED_TOPOLOGY_EVALUATION_20261123.md  大候选池与延迟精评的消融、真实搜索量和质量回退诊断
│   ├── PPO_DIAGNOSIS_20261123.md  现有PPO瓶颈、配对诊断与下一轮消融计划
│   ├── QUALITY_TARGET_ALIGNMENT_20261123.md  参考校准、优化后预测、选择错序和完整布局质量的分层验证
│   ├── RL_HANDOFF.md  该主题的协议、来源、实施及复现说明
│   ├── RL_HANDOFF_V2.md  该主题的协议、来源、实施及复现说明
│   ├── RL_OBSERVATION_V2.md  完整软约束统计、13/36维输入和v2策略权重协议
│   ├── RL_QUALITY_TARGET_V1.md  统一官方gap形式、固定预测参考与优化后质量监督协议
│   ├── RL_SEARCH_V3.md  该主题的协议、来源、实施及复现说明
│   ├── RL_SEARCH_V4.md  拓扑候选图、规范解码、快筛预算与延迟尺寸精评协议
│   ├── SOFT_OBSERVATION_EVALUATION_20261123.md  新版PPO双种子质量、软约束、时间与布局对照结果
│   ├── TRANSFORMER_TRAINING.md  该主题的协议、来源、实施及复现说明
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
│   │   │   │   │   │   └── v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/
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
│   │   │   │   ├── v024_groupflow_ppo/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v024_groupflow_ppo__my_optimizer__cases_all100__20261123_012121_052775_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v025_groupflow_annealed/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v025_groupflow_annealed__my_optimizer__cases_0-49-99__20261123_024057_664698_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v026_groupflow_adapted_ppo/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v026_groupflow_adapted_ppo__my_optimizer__cases_0-49-99__20261123_035333_272168_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v027_groupflow_sizing_first/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v027_groupflow_sizing_first__my_optimizer__cases_0-49-99__20261123_043716_611758_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v028_soft_observation_ppo/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v028_soft_observation_ppo__my_optimizer__cases_0-49-99__20261123_150108_842221_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v029_guided_topology/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v029_guided_topology__my_optimizer__cases_0-49-99__20261123_165254_237277_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v030_calibrated_quality/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v030_calibrated_quality__my_optimizer__cases_0-49-99__20261123_185329_784431_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   ├── v031_bounded_quality/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v031_bounded_quality__my_optimizer__cases_0-49-99__20261123_185412_699427_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │   │   ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │   │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │   │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │   │   └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   │   └── v032_deferred_quality/
│   │   │   │       ├── runs/
│   │   │   │       │   └── v032_deferred_quality__my_optimizer__cases_0-49-99__20261123_185452_064784_seed20261011/
│   │   │   │       │       ├── config.json  原始命令、数据/源码/权重及环境指纹
│   │   │   │       │       ├── diagnostics.json  官方逐例线长、面积和硬软违反
│   │   │   │       │       └── summary.json  逐例本地成本、solve时间与验收状态
│   │   │   │       ├── CHECKPOINTS.json  多阶段模型的权重位置与角色
│   │   │   │       ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │   │       ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │   │       └── my_optimizer.py  本版本官方MyOptimizer接口入口
│   │   │   └── INDEX.md  全部正式运行及结果索引
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── fetch_transformer_data.py  固定原始分片下载和SHA校验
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
│   │   │       ├── v009_pretrained_direct/
│   │   │       │   ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │       │   ├── RESULTS.md  实验结果、选择依据及公开验收状态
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
│   │   │       └── v015_deferred_quality/
│   │   │           ├── DESIGN.md  本版本算法、约束、来源和局限
│   │   │           ├── RESULTS.md  实验结果、选择依据及公开验收状态
│   │   │           ├── SELECTION.json  具名实验、审计或性能证据与指纹
│   │   │           ├── VALIDATION.json  组件验证结果、环境和源码指纹
│   │   │           └── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── geometry.py  几何优化、输出与实际硬约束检查
│   │   ├── model.py  神经网络架构和预测头
│   │   ├── requirements-geometry.txt  独立几何后端和合成检查的固定依赖
│   │   ├── search.py  拓扑搜索入口、跨轮状态和评分调度
│   │   └── train.py  该模块对应的数据、模型或几何实现
│   └── README.md  目录入口、文件级介绍与修改位置
├── scripts/
│   ├── ablate_deferred_quality.py  相同拓扑缓存与固定LP/尺寸次数的质量预测隔离复核
│   ├── audit_calibrated_selection.py  历史冻结布局的最终选择错序复核
│   ├── audit_data_split.py  原始样本级重复/共享几何及公开重合审计
│   ├── audit_ppo.py  冻结策略、梯度、动作分布与等预算随机对照的内部审计
│   ├── benchmark_bounded_quality.py  校准原始评分与有界质量预测的配对内部对照
│   ├── benchmark_calibrated_quality.py  目标校准与优化后预测的四组同预算内部对照
│   ├── benchmark_deferred_quality.py  原始前沿搜索后预测入围的配对内部对照
│   ├── benchmark_guided_topology.py  原8/64候选与拓扑快筛的同预算内部对照
│   ├── benchmark_holdout.py  干净内部原始任务与显式变体的完整求解比较
│   ├── benchmark_soft_observation.py  旧新PPO同初值、预算和种子的内部布局效果对照
│   ├── collect_post_sizing_quality.py  精评前观测与真实拓扑尺寸优化结果采集
│   ├── experiment_store.py  归档指纹、不可变版本和结果索引
│   ├── fit_bounded_post_quality.py  训练整题留出选择有界树预测及分歧惩罚
│   ├── fit_layout_quality_references.py  允许输入的参考尺度拟合与干净内部验证误差
│   ├── fit_post_sizing_quality.py  完整训练题分组的优化后预测和入围遗憾选择
│   ├── fit_quality_proxies.py  3000训练例双代理拟合、1024内部例只验证
│   ├── plot_soft_observation.py  配对布局的最大改善、最大回退与大规模图示
│   ├── run_ppo.py  一键运行PPO演示或两阶段训练并生成结果摘要
│   ├── score_report.py  按固定官方Alpha历史时间表重算各指标
│   ├── test_optimizer.py  统一官方输入、完整solve计时和坐标重评分
│   └── update_file_inventory.py  根据Git维护README的每文件目录树
├── tests/
│   ├── test_annealed_sizing.py  对应算法与接口的自动检查
│   ├── test_bounded_quality.py  对应算法与接口的自动检查
│   ├── test_budgeted_guided.py  对应算法与接口的自动检查
│   ├── test_calibrated_quality.py  对应算法与接口的自动检查
│   ├── test_data_split.py  对应算法与接口的自动检查
│   ├── test_deferred_quality.py  对应算法与接口的自动检查
│   ├── test_ecbl_ppo.py  对应算法与接口的自动检查
│   ├── test_experiment_store.py  对应算法与接口的自动检查
│   ├── test_final_geometry.py  对应算法与接口的自动检查
│   ├── test_fixed_rooms.py  对应算法与接口的自动检查
│   ├── test_floorset_ppo_training.py  对应算法与接口的自动检查
│   ├── test_groupflow.py  对应算法与接口的自动检查
│   ├── test_guided_topology.py  对应算法与接口的自动检查
│   ├── test_rl_geometry.py  对应算法与接口的自动检查
│   ├── test_sizing_first.py  对应算法与接口的自动检查
│   ├── test_soft_observation.py  对应算法与接口的自动检查
│   └── test_transformer.py  对应算法与接口的自动检查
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
│   │   │       │   └── v003_groupflow_sizing__my_optimizer__cases_0-49-99__20261123_024725_761451_seed20261011/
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

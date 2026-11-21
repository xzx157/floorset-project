# FloorSet 芯片布局规划

基于 Intel FloorSet 的 ICCAD 2026 Problem C，研究面积、连线、引脚及放置条件下的矩形布局。传统方法与机器学习并列；第一阶段独立完成官方输入到合法输出，第二阶段由其负责人维护，尚未接入正式求解。

当前部署 **v008_guarded_polish**：原54,829,419参数Transformer提供初值，连续形状/面积锥生成合法候选，逐位等价的编译扫描线提速，固定尺寸QP只接受参考值无关质量保护判定通过的局部修改。沿用原第10轮神经权重。

| 结果 | 当前实测 |
|---|---:|
| 官方Alpha历史逐例时间参考估分 ↓ | **0.749228** |
| 官方本地R=1分 ↓ | **1.067816** |
| 原始公开规模 | 100例，21～120模块 |
| 官方硬检查 / 非负 / 坐标重评分 | **100/100 / 100/100 / 一致** |
| 相对v005逐例布局成本 | **100例不退化，48例改善** |
| 全部solve / 均值 | **54.02秒 / 0.540秒** |
| P95 / 最慢 | 1.951秒 / 3.315秒 |

参考估分使用[官方Alpha时间表](docs/official/README.md)，不是组织方榜单成绩。它从旧最佳0.779486降至0.749228，solve从58.22秒降至54.02秒。94例时间项已触底，纯加速余量约0.00176分；主要剩余空间在布局拓扑、边界、分组和神经初值。[公式各项与逐例审计](ml/initial_placement/experiments/versions/v008_guarded_polish/RESULTS.md)

本轮保留了回退：v006参考分0.812247、v007为0.791360；v009额外精修内部收益不足，未公开验收。没有覆盖失败或挑最快重跑。局部质量保护不包含额外时间，也不证明全局最优；软时限会使部分QP候选受机器负载影响。

原训练56,000例，内部审计后10,752例。公开从未进入神经梯度或代理拟合；跨版本公开比较仍有选择偏差，没有隐藏测试结论。旧v004的97例负坐标限制也如实保留。[数据协议](docs/DATA_PROTOCOL.md)

先读[第一阶段文件与修改方向](ml/initial_placement/README.md)，训练来源与单A100命令见[训练指南](docs/TRANSFORMER_TRAINING.md)，官方接口见[GUIDE](GUIDE.md)。服务器项目材料位于当前账户 `$HOME/芯片设计自动化/`。

## 文件介绍

以下列出当前Git版本的每个文件。v008为当前部署，其他版本保存历史对照或负面结果；第二阶段保持原样。

```text
project/
├── docs/
│   ├── official/
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   └── alpha_median_runtimes.csv  原样官方Alpha逐例历史中位时间
│   ├── DATA_PROTOCOL.md  数据隔离、共享几何排除、精度修正及选择偏差
│   ├── TIMING_AND_SCORING.md  官方公式、Alpha来源、当前指标和计时边界
│   ├── TRANSFORMER_TRAINING.md  原训练来源、课程环境和训练/恢复命令
│   ├── environment-a100.txt  课程Python3.10 A100固定依赖
│   └── environment-windows-cpu.txt  传统方法Windows CPU历史环境
├── ml/
│   ├── initial_placement/
│   │   ├── experiments/
│   │   │   ├── versions/
│   │   │   │   ├── v003_transformer/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   ├── v003_transformer__my_optimizer__cases_all100__20261121_030747_472827_seed20261011/
│   │   │   │   │   │   │   ├── config.json  原始命令、数据/源码/权重和环境指纹
│   │   │   │   │   │   │   ├── diagnostics.json  官方逐例线长、面积和约束违反
│   │   │   │   │   │   │   └── summary.json  逐例本地成本、时间和验收状态
│   │   │   │   │   │   └── v003_transformer__my_optimizer__cases_all100__20261121_125948_450716_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重和环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和约束违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、时间和验收状态
│   │   │   │   │   ├── DESIGN.md  本版算法、约束、来源和局限
│   │   │   │   │   ├── TRAINING.json  历史训练来源和权重记录
│   │   │   │   │   ├── contact_repair.py  保持硬几何的短程接触修复
│   │   │   │   │   ├── flexible.py  历史共享对数宽高比逐次投影
│   │   │   │   │   ├── input.py  模块、引脚、约束组token及关系编码
│   │   │   │   │   ├── legalize.py  本版候选生成、合法化调度与输出检查
│   │   │   │   │   ├── loss.py  监督、几何课程和可微位移目标
│   │   │   │   │   ├── model.py  关系Transformer及几何预测头
│   │   │   │   │   ├── my_optimizer.py  该版本官方MyOptimizer接口入口
│   │   │   │   │   └── output.py  面积/共享形状解码及固定几何恢复
│   │   │   │   ├── v004_compact/
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v004_compact__my_optimizer__cases_all100__20261121_124514_622382_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重和环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和约束违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、时间和验收状态
│   │   │   │   │   ├── CLEAN_SELECTION.json  完整干净内部集第9/10轮权重复核
│   │   │   │   │   ├── DATA_AUDIT.json  样本级几何审计及manifest指纹
│   │   │   │   │   ├── DESIGN.md  本版算法、约束、来源和局限
│   │   │   │   │   ├── MODEL.json  源码/校准/权重指纹及冻结或未采用状态
│   │   │   │   │   ├── TIMING.json  历史同步计时与时间情景
│   │   │   │   │   ├── compact.py  历史活跃集IRLS-QP紧凑化
│   │   │   │   │   ├── contact_repair.py  保持硬几何的短程接触修复
│   │   │   │   │   ├── flexible.py  历史共享对数宽高比逐次投影
│   │   │   │   │   ├── input.py  模块、引脚、约束组token及关系编码
│   │   │   │   │   ├── kernels.py  缓存质量统计、方向选择与几何内核
│   │   │   │   │   ├── legalize.py  本版候选生成、合法化调度与输出检查
│   │   │   │   │   ├── loss.py  监督、几何课程和可微位移目标
│   │   │   │   │   ├── model.py  关系Transformer及几何预测头
│   │   │   │   │   ├── my_optimizer.py  该版本官方MyOptimizer接口入口
│   │   │   │   │   └── output.py  面积/共享形状解码及固定几何恢复
│   │   │   │   ├── v005_neural_physics/
│   │   │   │   │   ├── alpha_reference/
│   │   │   │   │   │   ├── per_case.csv  100例绝对指标、参考、R/T、权重和贡献
│   │   │   │   │   │   └── score_breakdown.json  Alpha估分、公式各项、计时及贡献
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v005_neural_physics__my_optimizer__cases_all100__20261121_142558_119849_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重和环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和约束违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、时间和验收状态
│   │   │   │   │   ├── DESIGN.md  本版算法、约束、来源和局限
│   │   │   │   │   ├── INITIALIZATION.json  新进程加载和固定合成签名编译时间
│   │   │   │   │   ├── MODEL.json  源码/校准/权重指纹及冻结或未采用状态
│   │   │   │   │   ├── PROXY_CALIBRATION.json  本版冻结的训练集成本校准
│   │   │   │   │   ├── RESULTS.md  本版验收结果或未采用结论
│   │   │   │   │   ├── conic.py  本版位置/形状联合精确面积锥合法化
│   │   │   │   │   ├── contact_repair.py  保持硬几何的短程接触修复
│   │   │   │   │   ├── continuous.py  编译解析梯度与L-BFGS-B中心/形状优化
│   │   │   │   │   ├── geometry.py  共享形状、组树、量化和硬检查
│   │   │   │   │   ├── input.py  模块、引脚、约束组token及关系编码
│   │   │   │   │   ├── kernels.py  缓存质量统计、方向选择与几何内核
│   │   │   │   │   ├── legalize.py  本版候选生成、合法化调度与输出检查
│   │   │   │   │   ├── loss.py  监督、几何课程和可微位移目标
│   │   │   │   │   ├── model.py  关系Transformer及几何预测头
│   │   │   │   │   ├── my_optimizer.py  该版本官方MyOptimizer接口入口
│   │   │   │   │   ├── output.py  面积/共享形状解码及固定几何恢复
│   │   │   │   │   └── topology.py  非重叠DAG传递边约简
│   │   │   │   ├── v006_constraint_polish/
│   │   │   │   │   ├── alpha_reference/
│   │   │   │   │   │   ├── per_case.csv  100例绝对指标、参考、R/T、权重和贡献
│   │   │   │   │   │   └── score_breakdown.json  Alpha估分、公式各项、计时及贡献
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v006_constraint_polish__my_optimizer__cases_all100__20261121_151601_779954_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重和环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和约束违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、时间和验收状态
│   │   │   │   │   ├── DESIGN.md  本版算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部试验、配置和源码指纹
│   │   │   │   │   ├── MODEL.json  源码/校准/权重指纹及冻结或未采用状态
│   │   │   │   │   ├── OPERATOR_BENCHMARK.json  线长二次项编译累加的合成微基准
│   │   │   │   │   ├── PROFILE.json  内部GPU同步阶段和初始化实测
│   │   │   │   │   ├── PROXY_CALIBRATION.json  本版冻结的训练集成本校准
│   │   │   │   │   ├── RESULTS.md  本版验收结果或未采用结论
│   │   │   │   │   ├── conic.py  本版位置/形状联合精确面积锥合法化
│   │   │   │   │   ├── contact_repair.py  保持硬几何的短程接触修复
│   │   │   │   │   ├── continuous.py  编译解析梯度与L-BFGS-B中心/形状优化
│   │   │   │   │   ├── geometry.py  共享形状、组树、量化和硬检查
│   │   │   │   │   ├── input.py  模块、引脚、约束组token及关系编码
│   │   │   │   │   ├── kernels.py  缓存质量统计、方向选择与几何内核
│   │   │   │   │   ├── legalize.py  本版候选生成、合法化调度与输出检查
│   │   │   │   │   ├── loss.py  监督、几何课程和可微位移目标
│   │   │   │   │   ├── model.py  关系Transformer及几何预测头
│   │   │   │   │   ├── my_optimizer.py  该版本官方MyOptimizer接口入口
│   │   │   │   │   ├── output.py  面积/共享形状解码及固定几何恢复
│   │   │   │   │   ├── polish.py  本版局部边界/接触精修及接收判定
│   │   │   │   │   └── topology.py  非重叠DAG传递边约简
│   │   │   │   ├── v007_budget_proxy/
│   │   │   │   │   ├── alpha_reference/
│   │   │   │   │   │   ├── per_case.csv  100例绝对指标、参考、R/T、权重和贡献
│   │   │   │   │   │   └── score_breakdown.json  Alpha估分、公式各项、计时及贡献
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v007_budget_proxy__my_optimizer__cases_all100__20261121_154943_687600_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重和环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和约束违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、时间和验收状态
│   │   │   │   │   ├── DESIGN.md  本版算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部试验、配置和源码指纹
│   │   │   │   │   ├── MODEL.json  源码/校准/权重指纹及冻结或未采用状态
│   │   │   │   │   ├── PROFILE.json  内部GPU同步阶段和初始化实测
│   │   │   │   │   ├── PROXY_CALIBRATION.json  本版冻结的训练集成本校准
│   │   │   │   │   ├── RESULTS.md  本版验收结果或未采用结论
│   │   │   │   │   ├── conic.py  本版位置/形状联合精确面积锥合法化
│   │   │   │   │   ├── contact_repair.py  保持硬几何的短程接触修复
│   │   │   │   │   ├── continuous.py  编译解析梯度与L-BFGS-B中心/形状优化
│   │   │   │   │   ├── geometry.py  共享形状、组树、量化和硬检查
│   │   │   │   │   ├── input.py  模块、引脚、约束组token及关系编码
│   │   │   │   │   ├── kernels.py  缓存质量统计、方向选择与几何内核
│   │   │   │   │   ├── legalize.py  本版候选生成、合法化调度与输出检查
│   │   │   │   │   ├── loss.py  监督、几何课程和可微位移目标
│   │   │   │   │   ├── model.py  关系Transformer及几何预测头
│   │   │   │   │   ├── my_optimizer.py  该版本官方MyOptimizer接口入口
│   │   │   │   │   ├── output.py  面积/共享形状解码及固定几何恢复
│   │   │   │   │   ├── polish.py  本版局部边界/接触精修及接收判定
│   │   │   │   │   ├── proxy.py  输入/神经初值的16维参考线长代理
│   │   │   │   │   └── topology.py  非重叠DAG传递边约简
│   │   │   │   ├── v008_guarded_polish/
│   │   │   │   │   ├── alpha_reference/
│   │   │   │   │   │   ├── per_case.csv  100例绝对指标、参考、R/T、权重和贡献
│   │   │   │   │   │   └── score_breakdown.json  Alpha估分、公式各项、计时及贡献
│   │   │   │   │   ├── runs/
│   │   │   │   │   │   └── v008_guarded_polish__my_optimizer__cases_all100__20261121_162103_504206_seed20261011/
│   │   │   │   │   │       ├── config.json  原始命令、数据/源码/权重和环境指纹
│   │   │   │   │   │       ├── diagnostics.json  官方逐例线长、面积和约束违反
│   │   │   │   │   │       └── summary.json  逐例本地成本、时间和验收状态
│   │   │   │   │   ├── DESIGN.md  本版算法、约束、来源和局限
│   │   │   │   │   ├── INTERNAL_EVIDENCE.json  内部试验、配置和源码指纹
│   │   │   │   │   ├── MODEL.json  源码/校准/权重指纹及冻结或未采用状态
│   │   │   │   │   ├── PROFILE.json  内部GPU同步阶段和初始化实测
│   │   │   │   │   ├── PROFILE_DETAILED.json  包含独立保护精修阶段的补充审计
│   │   │   │   │   ├── PROXY_CALIBRATION.json  本版冻结的训练集成本校准
│   │   │   │   │   ├── QUALITY_AUDIT.json  公开逐例质量不退化及倍率上界审计
│   │   │   │   │   ├── RESULTS.md  本版验收结果或未采用结论
│   │   │   │   │   ├── SCANLINE_BENCHMARK.json  扫描线逐位等价及约32倍微基准
│   │   │   │   │   ├── conic.py  本版位置/形状联合精确面积锥合法化
│   │   │   │   │   ├── contact_repair.py  保持硬几何的短程接触修复
│   │   │   │   │   ├── continuous.py  编译解析梯度与L-BFGS-B中心/形状优化
│   │   │   │   │   ├── geometry.py  共享形状、组树、量化和硬检查
│   │   │   │   │   ├── input.py  模块、引脚、约束组token及关系编码
│   │   │   │   │   ├── kernels.py  缓存质量统计、方向选择与几何内核
│   │   │   │   │   ├── legalize.py  本版候选生成、合法化调度与输出检查
│   │   │   │   │   ├── loss.py  监督、几何课程和可微位移目标
│   │   │   │   │   ├── model.py  关系Transformer及几何预测头
│   │   │   │   │   ├── my_optimizer.py  该版本官方MyOptimizer接口入口
│   │   │   │   │   ├── output.py  面积/共享形状解码及固定几何恢复
│   │   │   │   │   ├── polish.py  固定尺寸热启动QP与参考值无关质量保护
│   │   │   │   │   ├── scanline.py  与v005逐位等价的编译扫描线
│   │   │   │   │   └── topology.py  非重叠DAG传递边约简
│   │   │   │   └── v009_guarded_continuation/
│   │   │   │       ├── DESIGN.md  本版算法、约束、来源和局限
│   │   │   │       ├── INTERNAL_EVIDENCE.json  内部试验、配置和源码指纹
│   │   │   │       ├── MODEL.json  源码/校准/权重指纹及冻结或未采用状态
│   │   │   │       ├── PROXY_CALIBRATION.json  本版冻结的训练集成本校准
│   │   │   │       ├── RESULTS.md  本版验收结果或未采用结论
│   │   │   │       ├── conic.py  本版位置/形状联合精确面积锥合法化
│   │   │   │       ├── contact_repair.py  保持硬几何的短程接触修复
│   │   │   │       ├── continuous.py  编译解析梯度与L-BFGS-B中心/形状优化
│   │   │   │       ├── geometry.py  共享形状、组树、量化和硬检查
│   │   │   │       ├── input.py  模块、引脚、约束组token及关系编码
│   │   │   │       ├── kernels.py  缓存质量统计、方向选择与几何内核
│   │   │   │       ├── legalize.py  本版候选生成、合法化调度与输出检查
│   │   │   │       ├── loss.py  监督、几何课程和可微位移目标
│   │   │   │       ├── model.py  关系Transformer及几何预测头
│   │   │   │       ├── my_optimizer.py  该版本官方MyOptimizer接口入口
│   │   │   │       ├── output.py  面积/共享形状解码及固定几何恢复
│   │   │   │       ├── polish.py  本版局部边界/接触精修及接收判定
│   │   │   │       ├── scanline.py  与v005逐位等价的编译扫描线
│   │   │   │       └── topology.py  非重叠DAG传递边约简
│   │   │   └── INDEX.md  正式实验运行及结果索引
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── fetch_transformer_data.py  固定修订原始分片下载与SHA-256
│   │   ├── train_transformer.py  单GPU BF16训练、内部验证与恢复
│   │   └── transformer_dataset.py  划分审计、原始允许几何和监督样本
│   ├── layout_refinement/
│   │   ├── README.md  目录入口、文件级介绍与修改位置
│   │   ├── model.py  第二阶段候选收益网络，由该阶段负责人维护
│   │   └── train.py  第二阶段独立训练入口
│   └── README.md  目录入口、文件级介绍与修改位置
├── scripts/
│   ├── audit_data_split.py  公开精确重复及内部共享几何审计
│   ├── benchmark_holdout.py  内部原始任务、显式MIB变体和异常保留检查
│   ├── experiment_store.py  版本指纹、归档保护与实验索引
│   ├── fit_reference_proxy.py  v007训练集岭回归拟合及只读内部验证
│   ├── profile_optimizer.py  GPU同步、基础/精修阶段和初始化审计
│   ├── score_report.py  原官方公式加Alpha逐例时间复算
│   ├── select_checkpoint.py  完整干净内部集复核原检查点
│   └── test_optimizer.py  官方完整验收、坐标输出和重评分
├── tests/
│   ├── test_budget_proxy.py  预算恢复与代理平移/缩放不变性测试
│   ├── test_constraint_polish.py  移动外框、L1、原始坐标及二次项等价测试
│   ├── test_data_split.py  共享几何排除和过期清单阻断测试
│   ├── test_experiment_store.py  归档和源/权重保护测试
│   ├── test_fast_kernels.py  向量化等价及紧凑化测试
│   ├── test_groupflow.py  传统方法硬约束和分组测试
│   ├── test_guarded_polish.py  扫描线逐位等价和官方公式保护判定测试
│   ├── test_physics.py  解析梯度、面积锥、非负和拓扑恢复测试
│   └── test_transformer.py  约束编码、共享形状、梯度和投影测试
├── traditional/
│   ├── experiments/
│   │   ├── versions/
│   │   │   └── v002_groupflow/
│   │   │       ├── runs/
│   │   │       │   └── v002_groupflow__my_optimizer__cases_all100__20261121_025014_148377_seed20261011/
│   │   │       │       ├── config.json  原始命令、数据/源码/权重和环境指纹
│   │   │       │       ├── diagnostics.json  官方逐例线长、面积和约束违反
│   │   │       │       └── summary.json  逐例本地成本、时间和验收状态
│   │   │       ├── DESIGN.md  本版算法、约束、来源和局限
│   │   │       └── my_optimizer.py  该版本官方MyOptimizer接口入口
│   │   ├── INDEX.md  正式实验运行及结果索引
│   │   └── README.md  目录入口、文件级介绍与修改位置
│   └── README.md  目录入口、文件级介绍与修改位置
├── .gitattributes  归档源、校准与官方时间表的字节保护
├── .gitignore  数据、权重和完整输出的忽略规则
├── AGENTS.md  版本保护、数据隔离和单GPU工作约定
├── GUIDE.md  官方接口、环境和统一验收命令
└── README.md  目录入口、文件级介绍与修改位置
```

大文件留在服务器课程目录，不提交Git：

| 文件 | 内容 |
|---|---|
| `ml/initial_placement/data/transformer/manifest.json`、`worker_*/layouts_*.th` | 原始600分片、来源与哈希 |
| 同目录 `split_audit.json` | 共享几何排除清单 |
| `v008_guarded_polish/checkpoints/model.pt` | 当前原第10轮权重，与v005同SHA |
| `v004_compact/checkpoints/model.training.json` | 原训练完整记录 |
| `runs/<运行名>/solutions.json`、`result.json`、`rescore.json`、`run.log` | 原坐标、完整结果、重评分及日志 |
| `experiments/benchmarks/v008-final-original48/report.json` | 48个内部原始任务逐例对照 |
| `experiments/benchmarks/v008-final-compatible48/report.json` | 48个相容MIB变体对照 |
| `experiments/benchmarks/v008-mib-stress12/report.json` | 12个同面积MIB压力任务 |
| 课程目录 `artifacts/training-resume/manifest.json`、`source/.../train_transformer.py`、`checkpoints/last.pt` | 原训练源码与恢复状态 |
| 课程目录 `.venv/bin/python`、`logs/v008-public100.log`、`logs/v008-tests.log` | 环境、正式验收及50项测试日志 |

继续改进先建新版本。神经表示/训练改 `input.py/model.py/output.py/loss.py`，形状与拓扑改 `continuous.py/conic.py/geometry.py/kernels.py`，受保护精修改 `polish.py`，扫描线效率改 `scanline.py`。已归档源码、校准和权重不覆盖。

仓库根目录 [iccad2026contest/](../iccad2026contest/) 为官方模板和评测器，[LiteTensorDataTest/](../LiteTensorDataTest/) 为公开数据；官方原始资料保持原样，本项目修改限于 `project/`。

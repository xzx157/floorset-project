# 第一阶段：约束到合法布局

Windows CPU 候选 [v160](experiments/versions/v160_ecbl_room_q/DESIGN.md) 沿用 v159 初始布局，并调用 [v067 ECBL 局部搜索](../layout_refinement/experiments/versions/v067_ecbl_room_q/DESIGN.md)。两轮官方公开验证集平均布局 Cost 为 1.057851。A100 仍沿用已复测的 v156。

当前推荐 [v156_cached_position](experiments/versions/v156_cached_position/DESIGN.md)，入口由 [SELECTED.json](SELECTED.json) 指明。输入原始面积、连线、引脚、约束和允许固定几何，输出原编号 `(x,y,w,h)`；本阶段包括神经网络、合法化和全部精修。网络、校准和FP32权重仍为v020第10轮，本轮没有训练。

单A100三轮完整公开100题，solve **33.237→21.193秒（-36.24%）**，主时间情景Cost **0.769477→0.761643（-1.02%）**。布局R=1 Cost相对固定v057增加 **4.09%**，低于5%；900次全部硬合法、非负并原坐标重评分一致。已有本机原生缓存时，新进程构造均值 **5.041秒**，首次编译另列。[全部结果与公式](../../model_test/speed_floor/a100/speed_floor_20261204_165800/RESULTS.md) · [实现](../../model_test/speed_floor/METHOD.md) · [复现](../../GUIDE.md)

主时间分母为Alpha逐题中位×0.2610230631的估算，不是隐藏中位数或排行榜分。原Alpha分母下本版Cost上升，敏感性完整保留。5%限额固定锚定v57，不逐轮累计放宽；公开数据不参与训练或本轮预算调整。

## CPU 实验

[v159 的方法与复现](experiments/versions/v159_boundary_slack/DESIGN.md) 在 [v158 的稀疏投影](experiments/versions/v158_sparse_projection/DESIGN.md) 基础上加入贴边距离罚项，按需执行位置 QP，并恢复一次联合形状精修。两版均复用 v020 权重。Windows CPU 数据单独记录，A100 推荐入口保持 v156。

## 新增v159 / v160 A100测评

2026-12-16，原v159/v160各三轮完整100题：15.908/16.003秒，布局Cost1.056334/1.055323，主时间估分0.739721/0.739213。两批1800次全通过，初始化单列；当前部署入口保持原SELECTED.json。[完整报告](../../model_test/v159_v160_a100/RESULTS.md)。

文件：`../../model_test/v159_v160_a100/PLAN.json`固定协议；`RESULTS.md`/`RESULTS.json`汇总；各批`TIME_FACTORS.json`单列时间；`ASSET_PROVENANCE.json`记录原v160权重；各版本DESIGN.md补充本轮结果。归档推理源码与预算未改。

## 当前文件介绍

| 文件 | 职责 |
|---|---|
| SELECTED.json | 实际采用入口、共享权重、固定5%与总体Cost条件 |
| experiments/versions/v159_boundary_slack/my_optimizer.py | CPU 候选入口，贴边放宽时加入线性边距罚项 |
| experiments/versions/v158_sparse_projection/my_optimizer.py | 稀疏投影、位置 QP 分支与联合形状精修调度 |
| experiments/versions/v158_sparse_projection/projection.py | 重加权线长的二次上界与面积锥装配 |
| 上述两个版本各自的 CONFIG.json、CHECKPOINTS.json | 求解参数与共享权重路径 |
| 上述两个版本各自的 DESIGN.md、VALIDATION.json | 方法、局限、测试结果与指纹 |
| experiments/versions/v156_cached_position/my_optimizer.py | 官方MyOptimizer入口，启用本机原生缓存 |
| experiments/versions/v156_cached_position/CONFIG.json | 完整位置QP、零精确形状/邻域预算与原始连续迭代 |
| experiments/versions/v156_cached_position/CHECKPOINTS.json | 共享v020 checkpoint位置与指纹 |
| experiments/versions/v156_cached_position/DESIGN.md | 当前完整方法、依据、计时与依赖文件 |
| experiments/versions/v156_cached_position/INTERNAL_EVIDENCE.json | 2112次有效内部求解与最终新72组选择证据 |
| experiments/versions/v156_cached_position/PUBLIC_EVIDENCE.json | 全部900次公开验收与采用判定 |
| experiments/versions/v154_cached_kernels/cache.py | 不可变第一阶段原生核的持久缓存 |
| experiments/versions/v142_single_quality17/runtime.py | 本实例私有合法化调度安装 |
| experiments/versions/v142_single_quality17/legalize.py | 区分完整硬恢复与单个质量追加起点 |
| experiments/versions/v126_direct_lbfgsb/driver.py | 同一L-BFGS-B内核的直接调用 |
| experiments/versions/v126_direct_lbfgsb/SCIPY_LICENSE.txt | 派生驱动的SciPy许可证 |
| experiments/versions/v125_skip_zero_work/runtime.py | 实例私有几何执行图 |
| experiments/versions/v125_skip_zero_work/geometry.py | 位置QP、滑动、接触修复及零预算短路 |
| experiments/versions/v100_gap_relaxed/runtime.py | 单次初始投影与严格精度设置 |
| experiments/versions/v097_clarabel011_qdldl/backend.py | 私有Clarabel0.11.1 QDLDL装载，不覆盖0.9 |
| experiments/versions/v097_clarabel011_qdldl/runtime.py | 新后端的私有函数和锥类型绑定 |
| experiments/versions/v059_compiled_pipeline/continuous.py | 原80/120/140连续候选优化与解析梯度 |
| experiments/versions/v056_sparse_legalization/conic.py | 初始面积锥与稀疏装配 |
| experiments/versions/v053_compiled_contacts/position.py | 完整位置QP与保序累加 |
| experiments/versions/v020_refined_reference/input.py | 模块、引脚和约束token/关系输入 |
| experiments/versions/v020_refined_reference/model.py | 原关系Transformer、中心/形状/方向/接触预测头 |
| experiments/versions/v020_refined_reference/output.py | 面积、共享形状、固定几何基础解码 |
| experiments/versions/v067_scripted_transformer/script_model.py | 保留原数学操作的有类型前向 |
| experiments/versions/v020_refined_reference/CHECKPOINT.md | Release下载与校验说明 |
| experiments/versions/v020_refined_reference/CHECKPOINT.json | 权重字节数和SHA |
| experiments/versions/v020_refined_reference/checkpoints/model.pt | 运行环境中的219389084字节权重，Git忽略 |
| train_transformer.py | 新版本训练和恢复，禁止覆盖原权重 |
| transformer_dataset.py | 审计绑定、划分和按位保留允许几何 |
| fetch_transformer_data.py | 固定原始分片获取与来源校验 |
| experiments/INDEX.md | 历史运行索引；本轮证据见model_test/speed_floor |

已测算法或预算须复制为新版本再改。神经结构改原输入/模型/输出的版本副本；搜索改v142私有合法化链；几何预算与位置精修改v125调用链；算子适配改v126驱动。第二阶段由独立负责人维护，本轮未改动其代码。

## 历史集成与研究

实验入口 v038 将 GroupFlow 初值交给 v048，先尝试固定 room LP，再用多步 Q 调度真实矩形邻域。[内部消融](../layout_refinement/experiments/versions/v048_operator_q/RESULTS.md) · [公开验收](experiments/versions/v038_operator_q/RESULTS.md)

实验入口 v039 将同一 v048 策略接到 v020，12 题同初值内部对照加权 Cost 改善约 0.001%，公开基本样例两版均 3/3 合法且加权分基本一致。[v039 结果](experiments/versions/v039_v020_operator_q/RESULTS.md)

实验入口 v040 接在 v039 后修复残余贴边与分组。两组内部同初值实测相对 v039 加权 Cost 分别降低 0.518% 和 0.589%。官方公开百题两次均全数合法，R=1 Cost 分别为 1.035522 和 1.034453，同机 v039 为 1.034087。[v040 结果](experiments/versions/v040_v020_contacts/RESULTS.md)

实验入口 v041 在 Transformer 合法化后调用 v055 拓扑调度，最后对原布局和候选运行同一 v020 几何器 A。官方百题加权 Cost 为 1.041878，匹配预算的 v042 raw 为 1.041567。v043 采用 v056 的终局回报与分支切换校准，校准后的固定检查点执行 raw，百题 Cost 为 1.041825。三版均 100/100 硬合法。[旧 Q 验收](experiments/versions/v041_topology_a_q/RESULTS.md) · [raw 对照](experiments/versions/v042_topology_a_raw/RESULTS.md) · [新版与完整几何对照](experiments/versions/v043_topology_rollout_q/RESULTS.md)

v045 用显式合法化交接执行完整 A，官方公开百题加权 Cost 为 1.034170，100/100 硬合法。v058 按同题原版 A 的实耗匹配两种 raw 路线，48 道内部验证题上，直接完整 A、raw 单候选、raw 三候选分别为 1.235440、1.251408、1.290153。[同耗时评测](../layout_refinement/experiments/versions/v058_measured_geometry_budget/RESULTS.md) · [官方验收](experiments/versions/v045_measured_geometry_budget/RESULTS.md)

v046 去掉几何 A 的墙钟截止。直接 A 在官方公开百题上的加权 Cost 为 1.027629，100/100 硬合法。原版 v020 同机复跑为 1.037181，v046 的完整 solve 用时为 v020 的 2.06 倍。[官方验收](experiments/versions/v046_uncapped_geometry/RESULTS.md) · [内部拓扑对照](../layout_refinement/experiments/versions/v061_uncapped_topology/RESULTS.md)

v047 在同一合法化布局上测编解码、raw、保护选择与两版多步 Q，所有候选都采用无时限 A。官方公开百题的前十六保护选择从 1.027629 降至 1.025369，全部硬合法。[官方百题对照](experiments/versions/v047_public_uncapped_topology/RESULTS.md)

v048 面向含时间项的公开验证 Cost。它缩短 v020 形状精修，追加精确 HPWL 锥规划和保持接触的快速轴向滑动。公开百题同机复跑的 Alpha 历史中位数参考分从 v045 的 0.730815 降到 0.720274，完整 solve 从 122.943 秒降到 94.008 秒，全部硬合法。[含时百题对照](experiments/versions/v048_exact_geometry/RESULTS.md)

v049 限制位置 QP 整段耗时，按残余约束和估计质量缺口触发形状搜索。公开百题共用合法化输出的配对验证里，含时 Cost 从 v048 的 0.825432 降到 0.808525，布局 Cost 为 1.031063 → 1.034951。全部布局硬合法。[独立运行与配对结果](experiments/versions/v049_timed_contact_repair/RESULTS.md)

v050 从 v049 的合法布局恢复 ECBL 墙图，对残留贴边和分组问题尝试一次局部房间交换。官方公开百题配对中修复一项贴边违反，含时 Cost 从 0.719838 降到 0.719668，100/100 硬合法。[设计](experiments/versions/v050_ecbl_slot_search/DESIGN.md) · [编解码回归与含时评估](experiments/versions/v050_ecbl_slot_search/RESULTS.md)

v051 在 v050 终局检查贴边及分组连通残余，符合触发条件时用一次精确 HPWL 锥规划联合调整位置和尺寸。公开百题中布局分持平，含时 Cost 由 0.797744 升至 0.797758，当前含时优先版本仍为 v050。[设计](experiments/versions/v051_residual_cone/DESIGN.md) · [验证结果](experiments/versions/v051_residual_cone/RESULTS.md)

## 历史版本的测试依赖

复现包含早期初始布局版本的历史提交时，使用 OSQP 0.6 API。请在对应工作树的根目录安装依赖。

```powershell
& .\project\.venv\Scripts\python.exe -m pip install -r project/ml/initial_placement/requirements-test.txt
```

历史 QP 代码统一使用 OSQP 参数名 `polish`，不再使用不存在的 `polishing`。

向第二阶段交接时遵循[交接协议 v2](../../docs/RL_HANDOFF_V2.md)：现有 `solve` 的合法矩形仍由适配器包装，并记录来源版本和权重指纹；固定 room 和 block 映射由 RL 阶段在拓扑/尺寸确定后解码，第一阶段接口不变。

公开100例全部硬合法、非负且坐标重评分一致。**Alpha官方历史逐例时间参考0.739267，本地R=1分1.042542，完整solve95.56秒**；参考估分不是榜单。相对v008有98例改善、2例持平；0.7尚未达到。[完整公式项、计时和审计](experiments/versions/v020_refined_reference/RESULTS.md)

沿用原54,829,419参数Transformer第10轮权重；新增两个小型岭回归仅在3000训练例拟合，1024个干净内部例只验证。高精度QP避免接受墙钟中断的中间坐标；联合精修在固定/预放置和面积检查下调整MIB共享形状，代理余量允许线长/面积取舍。代理取舍有估计风险，实测无退化不保证所有未知参考下无退化。公开长期选择偏差仍存在。[数据协议](../../docs/DATA_PROTOCOL.md)

早期集成入口和对应的评测记录可从清理前的索引查阅。[初始布局历史评测索引](https://github.com/xzx157/floorset-project/blob/b036e0d0e45362270e3d5bbb729bf3ed556ee33c/project/ml/initial_placement/experiments/INDEX.md)

## 文件介绍

| 文件 | 职责 |
|---|---|
| [CHECKPOINT.md](experiments/versions/v020_refined_reference/CHECKPOINT.md) | Release权重下载、安装及校验 |
| [CHECKPOINT.json](experiments/versions/v020_refined_reference/CHECKPOINT.json) | 资产URL、字节数和SHA |
| fetch_transformer_data.py | 固定原始分片下载及哈希 |
| transformer_dataset.py | 干净划分、审计绑定与允许几何 |
| train_transformer.py | 单GPU神经训练和恢复 |
| experiments/INDEX.md | 当前保留的正式运行索引 |
| [alpha_reference/per_case.csv](experiments/versions/v020_refined_reference/alpha_reference/per_case.csv) | 100例原始指标、参考和分数 |
| [alpha_reference/score_breakdown.json](experiments/versions/v020_refined_reference/alpha_reference/score_breakdown.json) | 完整公式项和时间贡献 |
| [conic.py](experiments/versions/v020_refined_reference/conic.py) | 位置/尺寸联合面积锥合法化 |
| [contact_repair.py](experiments/versions/v020_refined_reference/contact_repair.py) | 短程分组接触修复 |
| [continuous.py](experiments/versions/v020_refined_reference/continuous.py) | 中心/共享形状的连续优化 |
| [DESIGN.md](experiments/versions/v020_refined_reference/DESIGN.md) | 冻结设计原件 |
| [geometry.py](experiments/versions/v020_refined_reference/geometry.py) | 共享形状、固定几何恢复和硬检查 |
| [input.py](experiments/versions/v020_refined_reference/input.py) | 官方输入、模块/引脚/组token与关系编码 |
| [INTERNAL_EVIDENCE.json](experiments/versions/v020_refined_reference/INTERNAL_EVIDENCE.json) | 内部选型和代理训练摘要 |
| [kernels.py](experiments/versions/v020_refined_reference/kernels.py) | 线长、外框、软违反及关系内核 |
| [legalize.py](experiments/versions/v020_refined_reference/legalize.py) | 候选生成、调度、筛选与合法化 |
| [loss.py](experiments/versions/v020_refined_reference/loss.py) | 原监督、几何课程和位移损失 |
| [MODEL.json](experiments/versions/v020_refined_reference/MODEL.json) | 原源码/校准/权重冻结指纹 |
| [model.py](experiments/versions/v020_refined_reference/model.py) | 关系Transformer和预测头 |
| [my_optimizer.py](experiments/versions/v020_refined_reference/my_optimizer.py) | 官方MyOptimizer入口与完整第一阶段调度 |
| [neighborhood.py](experiments/versions/v020_refined_reference/neighborhood.py) | 联合形状/位置精修及代理成本取舍 |
| [output.py](experiments/versions/v020_refined_reference/output.py) | 中心、面积和共享形状解码 |
| [polish.py](experiments/versions/v020_refined_reference/polish.py) | 高精度固定形状QP |
| [PROFILE.json](experiments/versions/v020_refined_reference/PROFILE.json) | 历史初始化/阶段计时 |
| [proxy.py](experiments/versions/v020_refined_reference/proxy.py) | 输入特征和双参考成本预测 |
| [PROXY_CALIBRATION.json](experiments/versions/v020_refined_reference/PROXY_CALIBRATION.json) | 原校准与训练代理参数 |
| [QUALITY_AUDIT.json](experiments/versions/v020_refined_reference/QUALITY_AUDIT.json) | 逐例阶段成本审计 |
| [RESULTS.md](experiments/versions/v020_refined_reference/RESULTS.md) | 最终测量入口 |
| [runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/config.json](experiments/versions/v020_refined_reference/runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/config.json) | 正式配置和指纹 |
| [runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/diagnostics.json](experiments/versions/v020_refined_reference/runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/diagnostics.json) | 官方线长/面积和约束诊断 |
| [runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/summary.json](experiments/versions/v020_refined_reference/runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/summary.json) | 正式逐例成本与完整时间 |
| [scanline.py](experiments/versions/v020_refined_reference/scanline.py) | 编译扫描线候选 |
| [topology.py](experiments/versions/v020_refined_reference/topology.py) | 分离DAG传递约简 |
| [my_optimizer.py（v051）](experiments/versions/v051_residual_cone/my_optimizer.py)、[geometry.py（v051）](experiments/versions/v051_residual_cone/geometry.py) | 官方入口、残余触发和额外锥规划验收 |
| [audit.py（v051）](experiments/versions/v051_residual_cone/audit.py)、[DESIGN.md（v051）](experiments/versions/v051_residual_cone/DESIGN.md)、[CHECKPOINTS.json（v051）](experiments/versions/v051_residual_cone/CHECKPOINTS.json)、[SELECTION.json（v051）](experiments/versions/v051_residual_cone/SELECTION.json)、[RESULTS.md（v051）](experiments/versions/v051_residual_cone/RESULTS.md) | 内部预算比较、算法依据、冻结配置和复现 |
| [my_optimizer.py（v051 计时探针）](experiments/versions/v051_residual_cone/timing_probe/my_optimizer.py)、[report.py（v051 计时探针）](experiments/versions/v051_residual_cone/timing_probe/report.py)、[DESIGN.md（v051 计时探针）](experiments/versions/v051_residual_cone/timing_probe/DESIGN.md)、[CHECKPOINTS.json（v051 计时探针）](experiments/versions/v051_residual_cone/timing_probe/CHECKPOINTS.json) | 同一 v050 终局的逐题配对与官方重评分 |
| [my_optimizer.py（v050）](experiments/versions/v050_ecbl_slot_search/my_optimizer.py)、[slots.py（v050）](experiments/versions/v050_ecbl_slot_search/slots.py)、[search.py（v050）](experiments/versions/v050_ecbl_slot_search/search.py) | 官方入口、容差内参考墙图和受保护的局部房间交换 |
| [audit.py（v050）](experiments/versions/v050_ecbl_slot_search/audit.py)、[DESIGN.md（v050）](experiments/versions/v050_ecbl_slot_search/DESIGN.md)、[CHECKPOINTS.json（v050）](experiments/versions/v050_ecbl_slot_search/CHECKPOINTS.json)、[SELECTION.json（v050）](experiments/versions/v050_ecbl_slot_search/SELECTION.json)、[RESULTS.md（v050）](experiments/versions/v050_ecbl_slot_search/RESULTS.md) | 内部回归、冻结权重预算和公开配对复现 |
| [my_optimizer.py（v050 计时探针）](experiments/versions/v050_ecbl_slot_search/timing_probe/my_optimizer.py)、[report.py（v050 计时探针）](experiments/versions/v050_ecbl_slot_search/timing_probe/report.py)、[DESIGN.md（v050 计时探针）](experiments/versions/v050_ecbl_slot_search/timing_probe/DESIGN.md)、[CHECKPOINTS.json（v050 计时探针）](experiments/versions/v050_ecbl_slot_search/timing_probe/CHECKPOINTS.json) | 同一 v049 终局的逐题计时、官方重评分和 Alpha 参考重算 |
| [my_optimizer.py（v049）](experiments/versions/v049_timed_contact_repair/my_optimizer.py)、[geometry.py（v049）](experiments/versions/v049_timed_contact_repair/geometry.py)、[repair.py（v049）](experiments/versions/v049_timed_contact_repair/repair.py) | 官方入口、按需几何精修和计时保护的差约束修复 |
| [audit.py（v049）](experiments/versions/v049_timed_contact_repair/audit.py)、[CHECKPOINTS.json（v049）](experiments/versions/v049_timed_contact_repair/CHECKPOINTS.json)、[SELECTION.json（v049）](experiments/versions/v049_timed_contact_repair/SELECTION.json) | 内部同起点测量、冻结权重和预算 |
| [my_optimizer.py（v049 计时探针）](experiments/versions/v049_timed_contact_repair/timing_probe/my_optimizer.py)、[report.py（v049 计时探针）](experiments/versions/v049_timed_contact_repair/timing_probe/report.py)、[CHECKPOINTS.json（v049 计时探针）](experiments/versions/v049_timed_contact_repair/timing_probe/CHECKPOINTS.json)、[DESIGN.md（v049 计时探针）](experiments/versions/v049_timed_contact_repair/timing_probe/DESIGN.md) | 公开百题共享前置阶段、执行顺序交替及官方重评分 |
| [DESIGN.md（v049）](experiments/versions/v049_timed_contact_repair/DESIGN.md)、[RESULTS.md（v049）](experiments/versions/v049_timed_contact_repair/RESULTS.md) | 预算、接收约束、独立与配对含时分以及复现 |
| [my_optimizer.py（v048）](experiments/versions/v048_exact_geometry/my_optimizer.py)、[geometry.py（v048）](experiments/versions/v048_exact_geometry/geometry.py)、[sweep.py（v048）](experiments/versions/v048_exact_geometry/sweep.py) | 官方入口、短时 A、精确线长子问题与接触成分滑动 |
| [audit.py（v048）](experiments/versions/v048_exact_geometry/audit.py)、[CHECKPOINTS.json（v048）](experiments/versions/v048_exact_geometry/CHECKPOINTS.json)、[SELECTION.json（v048）](experiments/versions/v048_exact_geometry/SELECTION.json) | 内部同起点对照、冻结权重和预算指纹 |
| [DESIGN.md（v048）](experiments/versions/v048_exact_geometry/DESIGN.md)、[RESULTS.md（v048）](experiments/versions/v048_exact_geometry/RESULTS.md) | 模型与适用范围、含时百题重算及复现命令 |
| [my_optimizer.py（v047）](experiments/versions/v047_public_uncapped_topology/my_optimizer.py)、[report.py（v047）](experiments/versions/v047_public_uncapped_topology/report.py) | 同起点拓扑策略官方入口、候选记录及官方统一重评分 |
| [CHECKPOINTS.json（v047）](experiments/versions/v047_public_uncapped_topology/CHECKPOINTS.json)、[SELECTION.json（v047）](experiments/versions/v047_public_uncapped_topology/SELECTION.json) | Transformer、参考代理和两版 Q 的冻结权重、源码及算量 |
| [DESIGN.md（v047）](experiments/versions/v047_public_uncapped_topology/DESIGN.md)、[RESULTS.md（v047）](experiments/versions/v047_public_uncapped_topology/RESULTS.md) | 官方百题同起点对照和耗时口径 |
| [geometry.py（v046）](experiments/versions/v046_uncapped_geometry/geometry.py)、[DESIGN.md（v046）](experiments/versions/v046_uncapped_geometry/DESIGN.md) | 无时限的原位 QP、完整八模式形状优化与计时 |
| [my_optimizer.py（v046）](experiments/versions/v046_uncapped_geometry/my_optimizer.py)、[CHECKPOINTS.json（v046）](experiments/versions/v046_uncapped_geometry/CHECKPOINTS.json)、[SELECTION.json（v046）](experiments/versions/v046_uncapped_geometry/SELECTION.json) | 直接 A 的官方入口、检查点和冻结指纹 |
| [RESULTS.md（v046）](experiments/versions/v046_uncapped_geometry/RESULTS.md) | 无时限 A 和原版 v020 的官方百题对照 |
| [polish.py（v044）](experiments/versions/v044_shared_geometry_budget/polish.py)、[geometry.py（v044）](experiments/versions/v044_shared_geometry_budget/geometry.py)、[DESIGN.md（v044）](experiments/versions/v044_shared_geometry_budget/DESIGN.md) | 限时位置 QP 与首次整体几何截止实现 |
| [geometry.py（v045）](experiments/versions/v045_measured_geometry_budget/geometry.py)、[DESIGN.md（v045）](experiments/versions/v045_measured_geometry_budget/DESIGN.md) | 逐轮保留及时通过硬约束与代理验证的形状改进 |
| [my_optimizer.py（v045）](experiments/versions/v045_measured_geometry_budget/my_optimizer.py)、[CHECKPOINTS.json（v045）](experiments/versions/v045_measured_geometry_budget/CHECKPOINTS.json)、[SELECTION.json（v045）](experiments/versions/v045_measured_geometry_budget/SELECTION.json) | 完整 A 入口、权重和冻结证据 |
| [RESULTS.md（v045）](experiments/versions/v045_measured_geometry_budget/RESULTS.md) | 内部选择与冻结后的官方百题验收 |
| [my_optimizer.py（v043）](experiments/versions/v043_topology_rollout_q/my_optimizer.py)、[DESIGN.md（v043）](experiments/versions/v043_topology_rollout_q/DESIGN.md) | 接入按终局回报训练并校准的拓扑调度器 |
| [CHECKPOINTS.json（v043）](experiments/versions/v043_topology_rollout_q/CHECKPOINTS.json)、[SELECTION.json（v043）](experiments/versions/v043_topology_rollout_q/SELECTION.json)、[RESULTS.md（v043）](experiments/versions/v043_topology_rollout_q/RESULTS.md) | 终局 Q 的权重路径、冻结记录与多方法官方百题对照 |
| [my_optimizer.py（v042）](experiments/versions/v042_topology_a_raw/my_optimizer.py)、[DESIGN.md（v042）](experiments/versions/v042_topology_a_raw/DESIGN.md)、[CHECKPOINTS.json（v042）](experiments/versions/v042_topology_a_raw/CHECKPOINTS.json)、[RESULTS.md（v042）](experiments/versions/v042_topology_a_raw/RESULTS.md) | 同预算 raw 入口、权重和官方百题对照 |
| [my_optimizer.py（v041）](experiments/versions/v041_topology_a_q/my_optimizer.py)、[DESIGN.md（v041）](experiments/versions/v041_topology_a_q/DESIGN.md) | 合法化、拓扑 Q、最终几何 A 的实验入口和阶段计时 |
| [CHECKPOINTS.json（v041）](experiments/versions/v041_topology_a_q/CHECKPOINTS.json)、[SELECTION.json（v041）](experiments/versions/v041_topology_a_q/SELECTION.json)、[RESULTS.md（v041）](experiments/versions/v041_topology_a_q/RESULTS.md) | 权重路径、冻结指纹与公开验收 |
| [my_optimizer.py（v040）](experiments/versions/v040_v020_contacts/my_optimizer.py)、[DESIGN.md（v040）](experiments/versions/v040_v020_contacts/DESIGN.md) | v020、算子 Q 和接触修复的官方入口与分阶段计时 |
| [CHECKPOINTS.json（v040）](experiments/versions/v040_v020_contacts/CHECKPOINTS.json)、[SELECTION.json（v040）](experiments/versions/v040_v020_contacts/SELECTION.json)、[RESULTS.md（v040）](experiments/versions/v040_v020_contacts/RESULTS.md) | 权重路径、冻结指纹、内部对照与官方验收 |
| [my_optimizer.py（v039）](experiments/versions/v039_v020_operator_q/my_optimizer.py)、[DESIGN.md（v039）](experiments/versions/v039_v020_operator_q/DESIGN.md) | 接入冻结的 v020 权重与 v048 策略，记录两阶段耗时 |
| [audit.py（v039）](experiments/versions/v039_v020_operator_q/audit.py)、[RESULTS.md（v039）](experiments/versions/v039_v020_operator_q/RESULTS.md) | 用同一份 v020 输入布局做内部配对，记录公开基本验收 |
| [CHECKPOINTS.json（v039）](experiments/versions/v039_v020_operator_q/CHECKPOINTS.json)、[SELECTION.json（v039）](experiments/versions/v039_v020_operator_q/SELECTION.json) | 三个检查点的路径及公开前冻结指纹 |
| [my_optimizer.py（v038）](experiments/versions/v038_operator_q/my_optimizer.py)、[DESIGN.md（v038）](experiments/versions/v038_operator_q/DESIGN.md) | GroupFlow 与 v048 算子 Q 的统一评测适配 |
| [CHECKPOINTS.json（v038）](experiments/versions/v038_operator_q/CHECKPOINTS.json)、[SELECTION.json（v038）](experiments/versions/v038_operator_q/SELECTION.json) | 输入参考模型与训练策略路径、权重和入口冻结指纹 |
| [RESULTS.md（v038）](experiments/versions/v038_operator_q/RESULTS.md) | 官方公开样例和传统基线比较 |
| [README.md](README.md) | 当前接口、源码、产物及修改位置 |
| [requirements-test.txt](requirements-test.txt) | 旧初始布局测试的 OSQP 0.6 兼容依赖 |
| [my_optimizer.py（v023）](experiments/versions/v023_topology_ppo/my_optimizer.py) | v020 合法初值与 ECBL PPO 轮末评价的两阶段入口 |
| [my_optimizer.py（v032）](experiments/versions/v032_deferred_quality/my_optimizer.py) | 原始评分构图后批量预测入围，优先精评原始最优 |
| [CHECKPOINTS.json（v032）](experiments/versions/v032_deferred_quality/CHECKPOINTS.json) | 复用冻结 Actor、参考模型和树模型，无新增拟合 |
| [DESIGN.md（v032）](experiments/versions/v032_deferred_quality/DESIGN.md) | 避免预测改变候选分布及统一公开验收 |
| [RESULTS.md（v032）](experiments/versions/v032_deferred_quality/RESULTS.md) | 公开前固定的后置预测采用证据及 3/3 合法验收 |
| [RL_HANDOFF_V2.md](../../docs/RL_HANDOFF_V2.md) | 合法初值、固定 room 位置 LP 及 RL 输入输出共同约定 |
| [fetch_transformer_data.py](fetch_transformer_data.py) | 固定原始分片下载、来源和SHA |
| [transformer_dataset.py](transformer_dataset.py) | 审计绑定、干净划分及按位保留允许几何 |
| [train_transformer.py](train_transformer.py) | 单GPU训练、内部验证和恢复 |
| [experiments/INDEX.md](experiments/INDEX.md) | 所有正式运行，包含回退 |

服务器额外保留checkpoints/model.pt、原始data/transformer/分片与split_audit.json，以及正式runs目录内solutions.json/result.json/rescore.json/run.log。权重和原始数据不提交Git。内部开发中间报告已清理；原证据摘要中的路径为历史标识。第二阶段未接入本次结果，保持独立。

# 第一阶段布局生成

当前推荐 **v020_refined_reference**：官方约束 → Transformer → 连续/面积锥候选 → 高精度QP → 共享形状与位置联合精修 → 原编号(x,y,w,h)。v023 实验入口在 v020 之后执行 ECBL 拓扑 PPO 搜索。

实验入口 v038 将 GroupFlow 初值交给 v048，先尝试固定 room LP，再用多步 Q 调度真实矩形邻域。[内部消融](../layout_refinement/experiments/versions/v048_operator_q/RESULTS.md) · [公开验收](experiments/versions/v038_operator_q/RESULTS.md)

v020 的原始权重可从 [GitHub Release](https://github.com/xzx157/floorset-project/releases/tag/v020-checkpoint) 下载，安装路径和 SHA-256 见下表。v039 将同一 v048 策略接到 v020，12 题同初值内部对照加权 Cost 改善约 0.001%，公开基本样例两版均 3/3 合法且加权分基本一致。[v039 结果](experiments/versions/v039_v020_operator_q/RESULTS.md)

实验入口 v040 接在 v039 后修复残余贴边与分组。两组内部同初值实测相对 v039 加权 Cost 分别降低 0.518% 和 0.589%。官方公开百题两次均全数合法，R=1 Cost 分别为 1.035522 和 1.034453，同机 v039 为 1.034087。[v040 结果](experiments/versions/v040_v020_contacts/RESULTS.md)

实验入口 v041 在 Transformer 合法化后调用 v055 拓扑调度，最后对原布局和候选运行同一 v020 几何器 A。官方百题加权 Cost 为 1.041878，匹配预算的 v042 raw 为 1.041567。v043 采用 v056 的终局回报与分支切换校准，校准后的固定检查点执行 raw，百题 Cost 为 1.041825。三版均 100/100 硬合法。[旧 Q 验收](experiments/versions/v041_topology_a_q/RESULTS.md) · [raw 对照](experiments/versions/v042_topology_a_raw/RESULTS.md) · [新版与完整几何对照](experiments/versions/v043_topology_rollout_q/RESULTS.md)

v045 用显式合法化交接执行完整 A，官方公开百题加权 Cost 为 1.034170，100/100 硬合法。v058 按同题原版 A 的实耗匹配两种 raw 路线，48 道内部验证题上，直接完整 A、raw 单候选、raw 三候选分别为 1.235440、1.251408、1.290153。[同耗时评测](../layout_refinement/experiments/versions/v058_measured_geometry_budget/RESULTS.md) · [官方验收](experiments/versions/v045_measured_geometry_budget/RESULTS.md)

v046 去掉几何 A 的墙钟截止。直接 A 在官方公开百题上的加权 Cost 为 1.027629，100/100 硬合法。原版 v020 同机复跑为 1.037181，v046 的完整 solve 用时为 v020 的 2.06 倍。[官方验收](experiments/versions/v046_uncapped_geometry/RESULTS.md) · [内部拓扑对照](../layout_refinement/experiments/versions/v061_uncapped_topology/RESULTS.md)

v047 在同一合法化布局上测编解码、raw、保护选择与两版多步 Q，所有候选都采用无时限 A。官方公开百题的前十六保护选择从 1.027629 降至 1.025369，全部硬合法。[官方百题对照](experiments/versions/v047_public_uncapped_topology/RESULTS.md)

以含时间项的公开验证 Cost 为目标，采用 v048。它缩短 v020 形状精修，追加精确 HPWL 锥规划和保持接触的快速轴向滑动。公开百题同机复跑的 Alpha 历史中位数参考分从 v045 的 0.730815 降到 0.720274，完整 solve 从 122.943 秒降到 94.008 秒，全部硬合法。[含时百题对照](experiments/versions/v048_exact_geometry/RESULTS.md)

v049 限制位置 QP 整段耗时，按残余约束和估计质量缺口触发形状搜索。公开百题共用合法化输出的配对验证里，含时 Cost 从 v048 的 0.825432 降到 0.808525，布局 Cost 为 1.031063 → 1.034951。全部布局硬合法。[独立运行与配对结果](experiments/versions/v049_timed_contact_repair/RESULTS.md)

v050 从 v049 的合法布局恢复 ECBL 墙图，对残留贴边和分组问题尝试一次局部房间交换。官方公开百题配对中修复一项贴边违反，含时 Cost 从 0.719838 降到 0.719668，100/100 硬合法。[设计](experiments/versions/v050_ecbl_slot_search/DESIGN.md) · [编解码回归与含时评估](experiments/versions/v050_ecbl_slot_search/RESULTS.md)

v051 在 v050 终局检查贴边及分组连通残余，符合触发条件时用一次精确 HPWL 锥规划联合调整位置和尺寸。公开百题中布局分持平，含时 Cost 由 0.797744 升至 0.797758，当前含时优先版本仍为 v050。[设计](experiments/versions/v051_residual_cone/DESIGN.md) · [验证结果](experiments/versions/v051_residual_cone/RESULTS.md)

## 测试依赖

旧初始布局测试使用 OSQP 0.6 API。若全量测试在导入 `osqp` 时失败，从仓库根目录执行：

```powershell
& .\project\.venv\Scripts\python.exe -m pip install -r project/ml/initial_placement/requirements-test.txt
```

历史 QP 代码统一使用 OSQP 参数名 `polish`，不再使用不存在的 `polishing`。

向第二阶段交接时遵循[交接协议 v2](../../docs/RL_HANDOFF_V2.md)：现有 `solve` 的合法矩形仍由适配器包装，并记录来源版本和权重指纹；固定 room 和 block 映射由 RL 阶段在拓扑/尺寸确定后解码，第一阶段接口不变。

公开100例全部硬合法、非负且坐标重评分一致。**Alpha官方历史逐例时间参考0.739267，本地R=1分1.042542，完整solve95.56秒**；参考估分不是榜单。相对v008有98例改善、2例持平；0.7尚未达到。[完整公式项、计时和审计](experiments/versions/v020_refined_reference/RESULTS.md)

沿用原54,829,419参数Transformer第10轮权重；新增两个小型岭回归仅在3000训练例拟合，1024个干净内部例只验证。高精度QP避免接受墙钟中断的中间坐标；联合精修在固定/预放置和面积检查下调整MIB共享形状，代理余量允许线长/面积取舍。代理取舍有估计风险，实测无退化不保证所有未知参考下无退化。公开长期选择偏差仍存在。[数据协议](../../docs/DATA_PROTOCOL.md)

## 文件介绍

| 文件 | 职责 |
|---|---|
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
| [my_optimizer.py（v036）](experiments/versions/v036_graph_advantage/my_optimizer.py)、[DESIGN.md（v036）](experiments/versions/v036_graph_advantage/DESIGN.md) | 原 v032 推理类加载控制变量训练 Actor，基线计算仅在训练时发生 |
| [CHECKPOINTS.json（v036）](experiments/versions/v036_graph_advantage/CHECKPOINTS.json) | v019 Actor 与原参考、原入围模型的位置 |
| [RESULTS.md（v036）](experiments/versions/v036_graph_advantage/RESULTS.md)、[RESULTS.md（v035）](experiments/versions/v035_graph_ppo/RESULTS.md) | 内部对照与不采用决定，公开基本合法性及完整 solve 时间 |
| `experiments/versions/v036_graph_advantage/runs/` | 冻结后统一公开验收的配置、摘要和本地完整输出 |
| [my_optimizer.py（v035）](experiments/versions/v035_graph_ppo/my_optimizer.py)、[DESIGN.md（v035）](experiments/versions/v035_graph_ppo/DESIGN.md) | 保持 v032 拓扑搜索与精评实现，只替换对齐训练后的 Actor 权重 |
| [CHECKPOINTS.json（v035）](experiments/versions/v035_graph_ppo/CHECKPOINTS.json) | 重训图搜索 Actor、原参考模型、原入围预测模型的本地路径 |
| `experiments/versions/v035_graph_ppo/runs/` | 冻结后统一公开验收的摘要、诊断及本地坐标和日志 |
| [my_optimizer.py（v034）](experiments/versions/v034_selection_ppo/my_optimizer.py)、[DESIGN.md（v034）](experiments/versions/v034_selection_ppo/DESIGN.md) | 已停止的职责迁移实验入口，未作公开验收或替换原策略 |
| [CHECKPOINTS.json（v034）](experiments/versions/v034_selection_ppo/CHECKPOINTS.json) | 新 PPO 和原参考模型的本地权重，加载时校验预算与候选池契约 |
| `experiments/versions/v034_selection_ppo/runs/` | 冻结后的公开最终验收配置、摘要、诊断及本地完整坐标/日志 |
| [my_optimizer.py（v033）](experiments/versions/v033_budgeted_quality/my_optimizer.py)、[DESIGN.md（v033）](experiments/versions/v033_budgeted_quality/DESIGN.md) | 限制初值精评并按计划 LP 档位预测、选择不同拓扑的独立实验入口 |
| [CHECKPOINTS.json（v033）](experiments/versions/v033_budgeted_quality/CHECKPOINTS.json) | 冻结 Actor、参考模型和新增预算条件树的本地路径 |
| [RESULTS.md（v033）](experiments/versions/v033_budgeted_quality/RESULTS.md) | 保留实验入口的内部证据、公开合法性和完整 solve 计时 |
| `experiments/versions/v033_budgeted_quality/runs/` | 统一公开最终验收的配置、摘要、诊断和本地完整坐标 |
| [README.md](README.md) | 当前接口、源码、产物及修改位置 |
| [requirements-test.txt](requirements-test.txt) | 旧初始布局测试的 OSQP 0.6 兼容依赖 |
| [my_optimizer.py（v023）](experiments/versions/v023_topology_ppo/my_optimizer.py) | v020 合法初值与 ECBL PPO 轮末评价的两阶段入口 |
| [my_optimizer.py（v028）](experiments/versions/v028_soft_observation_ppo/my_optimizer.py) | GroupFlow 合法初值与 13/36 维软约束观测 PPO 的集成入口 |
| [CHECKPOINTS.json（v028）](experiments/versions/v028_soft_observation_ppo/CHECKPOINTS.json) | v010 本地 v2 策略文件位置 |
| [DESIGN.md（v028）](experiments/versions/v028_soft_observation_ppo/DESIGN.md) | 观测升级、10 秒第二阶段预算及短训练验收边界 |
| [my_optimizer.py（v029）](experiments/versions/v029_guided_topology/my_optimizer.py) | GroupFlow 与大候选池、延迟尺寸精评的拓扑搜索入口 |
| [CHECKPOINTS.json（v029）](experiments/versions/v029_guided_topology/CHECKPOINTS.json) | 与 v028 相同的冻结 Actor 文件，便于比较推理分配 |
| [DESIGN.md（v029）](experiments/versions/v029_guided_topology/DESIGN.md) | v4 搜索预算、来源与统一验收命令 |
| [RESULTS.md（v029）](experiments/versions/v029_guided_topology/RESULTS.md) | 公开基本验收 3/3 合法；内部加权回退使本版保留为实验入口 |
| [my_optimizer.py（v030）](experiments/versions/v030_calibrated_quality/my_optimizer.py) | GroupFlow 与统一质量目标的集成入口；关闭未通过布局对照的回归预测 |
| [CHECKPOINTS.json（v030）](experiments/versions/v030_calibrated_quality/CHECKPOINTS.json) | 冻结 Actor 与参考尺度模型的位置 |
| [DESIGN.md（v030）](experiments/versions/v030_calibrated_quality/DESIGN.md) | 预测参考、统一评价链、监督边界及公开验收命令 |
| [RESULTS.md（v030）](experiments/versions/v030_calibrated_quality/RESULTS.md) | 统一目标的内部证据与公开基本验收 |
| [my_optimizer.py（v031）](experiments/versions/v031_bounded_quality/my_optimizer.py) | 校准目标与有界优化后质量预测的官方入口 |
| [CHECKPOINTS.json（v031）](experiments/versions/v031_bounded_quality/CHECKPOINTS.json) | Actor、原参考模型与有界树模型的本地位置 |
| [DESIGN.md（v031）](experiments/versions/v031_bounded_quality/DESIGN.md) | 仅替换质量先验，保留统一目标及预算 |
| [RESULTS.md（v031）](experiments/versions/v031_bounded_quality/RESULTS.md) | 内部回退及公开基本合法性，未采用为推荐 |
| [my_optimizer.py（v032）](experiments/versions/v032_deferred_quality/my_optimizer.py) | 原始评分构图后批量预测入围，优先精评原始最优 |
| [CHECKPOINTS.json（v032）](experiments/versions/v032_deferred_quality/CHECKPOINTS.json) | 复用冻结 Actor、参考模型和树模型，无新增拟合 |
| [DESIGN.md（v032）](experiments/versions/v032_deferred_quality/DESIGN.md) | 避免预测改变候选分布及统一公开验收 |
| [RESULTS.md（v032）](experiments/versions/v032_deferred_quality/RESULTS.md) | 公开前固定的后置预测采用证据及 3/3 合法验收 |
| `experiments/versions/v032_deferred_quality/runs/` | 本版统一验收生成的配置、摘要、诊断与本地完整输出 |
| `experiments/versions/v031_bounded_quality/runs/` | 本版统一验收的配置、摘要、诊断及本地坐标/日志 |
| `experiments/versions/v030_calibrated_quality/runs/` | 统一入口生成的配置、摘要、诊断与本地完整坐标/日志 |
| `experiments/versions/v029_guided_topology/runs/` | 统一验收生成的 `config.json`、`summary.json`、`diagnostics.json` 及本地坐标/日志 |
| `experiments/versions/v028_soft_observation_ppo/runs/` | 统一验收生成的本地坐标、日志与逐例摘要 |
| [RL_HANDOFF_V2.md](../../docs/RL_HANDOFF_V2.md) | 合法初值、固定 room 位置 LP 及 RL 输入输出共同约定 |
| [fetch_transformer_data.py](fetch_transformer_data.py) | 固定原始分片下载、来源和SHA |
| [transformer_dataset.py](transformer_dataset.py) | 审计绑定、干净划分及按位保留允许几何 |
| [train_transformer.py](train_transformer.py) | 单GPU训练、内部验证和恢复 |
| [experiments/INDEX.md](experiments/INDEX.md) | 所有正式运行，包含回退 |
| [input.py](experiments/versions/v020_refined_reference/input.py) | 输入模块、引脚、约束组token及成对关系 |
| [model.py](experiments/versions/v020_refined_reference/model.py) | 512维/8头/12编码层/4解码层的关系Transformer |
| [output.py](experiments/versions/v020_refined_reference/output.py) | 中心和共享形状解码，恢复固定/预放置 |
| [loss.py](experiments/versions/v020_refined_reference/loss.py) | 原训练监督、几何课程和可微松弛目标 |
| [my_optimizer.py](experiments/versions/v020_refined_reference/my_optimizer.py) | 原权重加载、官方solve与第一阶段完整调度 |
| [continuous.py](experiments/versions/v020_refined_reference/continuous.py) | 原L-BFGS-B中心/共享形状候选 |
| [geometry.py](experiments/versions/v020_refined_reference/geometry.py) | 相容MIB形状、量化与实际硬检查 |
| [conic.py](experiments/versions/v020_refined_reference/conic.py) | 原候选位置/尺寸联合面积锥合法化 |
| [topology.py](experiments/versions/v020_refined_reference/topology.py) | 分离DAG的传递边约简 |
| [kernels.py](experiments/versions/v020_refined_reference/kernels.py) | 缓存线长、外框、软违反与关系选择 |
| [scanline.py](experiments/versions/v020_refined_reference/scanline.py) | 复用v008逐位等价的编译扫描线 |
| [legalize.py](experiments/versions/v020_refined_reference/legalize.py) | 原候选生成、最多两路并行搜索及检查 |
| [contact_repair.py](experiments/versions/v020_refined_reference/contact_repair.py) | 短程分组接触平移修复 |
| [polish.py](experiments/versions/v020_refined_reference/polish.py) | 高精度Clarabel固定尺寸QP与保护接收 |
| [neighborhood.py](experiments/versions/v020_refined_reference/neighborhood.py) | 可移动外框、共享形状、线长支撑平面及代理取舍 |
| [proxy.py](experiments/versions/v020_refined_reference/proxy.py) | 16维输入/原神经输出特征与双参考代理预测 |
| [DESIGN.md](experiments/versions/v020_refined_reference/DESIGN.md) | 本版原理、预算、代理风险与局限 |
| [MODEL.json](experiments/versions/v020_refined_reference/MODEL.json) | 公开验收前源码/校准/权重冻结 |
| [PROXY_CALIBRATION.json](experiments/versions/v020_refined_reference/PROXY_CALIBRATION.json) | 原200例校准与3000训练例双代理参数/误差 |
| [INTERNAL_EVIDENCE.json](experiments/versions/v020_refined_reference/INTERNAL_EVIDENCE.json) | 完整内部对照与训练代理来源 |
| [QUALITY_AUDIT.json](experiments/versions/v020_refined_reference/QUALITY_AUDIT.json) | 原生成/QP/最终逐例成本、70次代理风险接收 |
| [PROFILE.json](experiments/versions/v020_refined_reference/PROFILE.json) | 内部同步阶段及7.63秒初始化 |
| [RESULTS.md](experiments/versions/v020_refined_reference/RESULTS.md) | 完整公开验收、历史回退及距0.7差距 |
| [score_breakdown.json](experiments/versions/v020_refined_reference/alpha_reference/score_breakdown.json) | 官方公式指标、时间和贡献 |
| [per_case.csv](experiments/versions/v020_refined_reference/alpha_reference/per_case.csv) | 100例绝对指标、参考值、R/T和权重 |
| [config.json](experiments/versions/v020_refined_reference/runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/config.json) | 原始命令、环境、数据/源码/权重指纹 |
| [summary.json](experiments/versions/v020_refined_reference/runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/summary.json) | 正式逐例成本、solve时间和状态 |
| [diagnostics.json](experiments/versions/v020_refined_reference/runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/diagnostics.json) | 原官方线长、外框、硬软违反 |

训练拟合与比较工具以project/为起点：

| 文件 | 职责 |
|---|---|
| [fit_quality_proxies.py](../../scripts/fit_quality_proxies.py) | 固定原Transformer、3000训练例拟合双参考代理，1024例只验证 |
| [benchmark_postprocess.py](../../scripts/benchmark_postprocess.py) | 保存的干净内部布局成对精修，追加时间不冒充完整solve |
| [benchmark_holdout.py](../../scripts/benchmark_holdout.py) | 完整输入到输出的内部成对比较，显式记录失败 |
| [test_optimizer.py](../../scripts/test_optimizer.py) | 原官方公开评测、完整计时与保存坐标重评分 |
| [score_report.py](../../scripts/score_report.py) | 固定官方Alpha历史时间逐例重算 |
| [test_shape_neighborhood.py](../../tests/test_shape_neighborhood.py) | 线长平面、面积、固定几何、代理尺度及QP接口回归 |
| [QUALITY_RESEARCH.md](../../docs/QUALITY_RESEARCH.md) | 各原型和正式回退的选择依据 |

全部历史版本的每个文件见[project文件树](../../README.md)。不覆盖已归档算法/校准/权重；改变算法先新建版本。当前没有把方向头直接候选或残余多起点研究接入正式入口。

仅服务器保存的大文件，相对本阶段：

| 文件 | 内容 |
|---|---|
| data/transformer/manifest.json、worker_*/layouts_*.th | 原始600分片、来源及哈希 |
| data/transformer/split_audit.json | 共享几何排除与公开精确重合审计 |
| experiments/versions/v020_refined_reference/checkpoints/model.pt | 原第10轮，SHA eace4c2dc2c0c8a4d35ee963f998f023dd473324d460ed7d78315d9243af4b27 |
| 当前版本runs/<运行>/solutions.json | 原模块编号最终矩形 |
| 同运行result.json、rescore.json、run.log | 完整结果、重评分与日志 |
| experiments/benchmarks/<试验>/report.json | 内部逐例输入标识、布局、成本和实际时间 |
| v004_compact/checkpoints/model.training.json | 原训练完整记录 |
| 课程artifacts/training-resume/manifest.json、source/.../train_transformer.py、checkpoints/last.pt | 原训练匹配源码和恢复状态 |

## 后续修改位置

| 目标 | 先建新版后修改 |
|---|---|
| 消除残余边界/分组 | continuous.py/conic.py/neighborhood.py；需要能改变接触树和全局分离拓扑 |
| 减少线长/外框正超额 | neighborhood.py与proxy.py，验证代理误差并保留真实硬检查 |
| 改善神经初值、结构表示 | input.py/model.py/output.py/loss.py；当前方向直接候选收益不足 |
| 新增训练 | train_transformer.py与transformer_dataset.py，绑定审计并只用训练划分 |
| 复核官方时间/分数 | test_optimizer.py与score_report.py，不用分阶段时间代替完整solve |
| 第二阶段接入 | 交由layout_refinement负责人，当前阶段不修改其文件 |

原生成仍有额外原点假设；固定拓扑邻域与代理误差限制改进，未证明全局最优。当前布局即便T全部触底仍为0.729779，后续核心是消除软违反与几何正超额。[单A100复现](../../docs/TRANSFORMER_TRAINING.md)

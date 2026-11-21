# 布局质量研究与选择

当前推荐v020，公开历史Alpha时间参考0.739267，本地R=1为1.042542；未达到0.7。研究侧重原始布局质量，不以纯吞吐或更小规模替代原任务。第二阶段保持原样。

原Transformer54,829,419参数、第10轮权重未更新。v017拟合的双参考岭回归仅使用3000训练例，1024干净内部例只验证，v020逐字节复用；线长/面积验证相对MAE为1.4021%/0.4105%。原训练56,000例，审计后内部集10,752例。公开不进入梯度/代理拟合，但长期跨版本公开反馈有选择偏差，不能称盲测或隐藏泛化。

## 核心发现

旧参考无关保护会拒绝同软违反率下的一切线长/面积互换，即使其中一项远低于参考。训练代理给出输入相关的余量，在保留真实硬检查和软违反不增加时，允许预测成本下降至少0.0005的取舍。这有估计风险；v020公开实际70次风险接收，最终98例改善、2例持平，但不能证明未知输入均不退化。

旧固定形状QP依赖墙钟中断，边界/接触恰好在容差附近会使软罚变化。v012完整公开虽改善几何，整体回退到0.767043；相对自身初值100例不退化，但其初值成本1.088580与v008存档1.067816不同。v019改用高精度锥QP，仅接收完成的解；v020结合这一修正与训练代理。

当前公开本地成本：原生成1.099050 → 高精度QP1.060517 → 共享形状/代理1.042542。完整solve从旧54.02秒增至95.56秒，增加时间已计分。所有T触底仍只有0.729779；需要继续减少软违反及几何正超额。

## 所有原型保留

下表内部分数仅同一行试验中成对比较，不能跨不同样本/规模/预算比较；追加精修时间不冒充完整solve。全部用干净内部原始任务，没有改公开约束。

| 版本 | 主要研究 | 内部观察 / 选择 |
|---|---|---|
| [v010_shape_neighborhood](../ml/initial_placement/experiments/versions/v010_shape_neighborhood/RESULTS.md) | 联合共享形状、移动外框、线长平面 | 固定48布局1.322146→1.263544；追加29.66秒。原型。 |
| [v011_contact_bundle](../ml/initial_placement/experiments/versions/v011_contact_bundle/RESULTS.md) | 精确接触吸附、剔除MIB不可修复余量 | 同48布局→1.255599，追加29.13秒。原型。 |
| [v012_shape_restoration](../ml/initial_placement/experiments/versions/v012_shape_restoration/RESULTS.md) | 边界角色拓扑及形状可行性恢复 | 同48布局→1.250411；完整36例1.184428→1.138268。公开回退0.767043，未采用。 |
| [v013_discrete_repair](../ml/initial_placement/experiments/versions/v013_discrete_repair/RESULTS.md) | 局部MILP重排 | 48例离散部分0次接收，收益不足；highspy仅课程虚拟环境可选依赖。 |
| [v014_neural_portfolio](../ml/initial_placement/experiments/versions/v014_neural_portfolio/RESULTS.md) | 原Transformer方向头直接候选 | 18完整例新增神经候选0次胜出；总体改善来自联合几何，不能归因方向头。 |
| [v015_selective_constraints](../ml/initial_placement/experiments/versions/v015_selective_constraints/RESULTS.md) | 逐个边界/接触的选择性修复 | 固定48布局→1.257697，未超过所选质量方案。 |
| [v016_guarded_multistart](../ml/initial_placement/experiments/versions/v016_guarded_multistart/RESULTS.md) | 额外17/41起点与保护筛选 | 完整36例1.147645，劣于同批v012的1.138268；额外起点仅2个较小例胜出。 |
| [v017_reference_guided](../ml/initial_placement/experiments/versions/v017_reference_guided/RESULTS.md) | 双训练代理与余量互换 | 固定48布局→1.252348；34次风险接收、实际0退化，追加22.69秒。 |
| [v018_conic_polish](../ml/initial_placement/experiments/versions/v018_conic_polish/RESULTS.md) | 高精度QP原型 | 接口类型错误导致36例失败，全部成本10保留；由v019修复。 |
| [v019_accurate_polish](../ml/initial_placement/experiments/versions/v019_accurate_polish/RESULTS.md) | 修复列表返回并完成高精度QP | 36例1.278640→1.202288；另一批1.266694→1.213561。 |
| [v020_refined_reference](../ml/initial_placement/experiments/versions/v020_refined_reference/RESULTS.md) | 高精度QP+双代理+共享形状 | 同批36例1.266694→1.211672；另一36例1.128607，全部硬合法。当前推荐。 |
| [v021_reference_generation](../ml/initial_placement/experiments/versions/v021_reference_generation/RESULTS.md) | 把训练代理提前到初始生成 | 另一36例1.129220，劣于同批v020的1.128607且更慢，未公开。 |
| [v022_constraint_portfolio](../ml/initial_placement/experiments/versions/v022_constraint_portfolio/RESULTS.md) | 仅残余软违反时追加另一生成目标 | 24例只改善1个70模块样例，加权1.162435→1.162288，增加3.95秒，未采用。 |

## 验证与复现

60项自动检查覆盖原接口/约束、线长支撑平面全局下界及有限差分、共享形状面积/固定几何、代理尺度一致性、缺少原神经输出的阻断，以及Clarabel列表返回回归。原官方100例、原模块规模与约束均保持。失败原型明确记失败，不过滤；v012/v020各冻结后公开只验收一次，没有挑最快重跑。

每版本DESIGN记录设计，MODEL记录源/权重/校准指纹，INTERNAL_EVIDENCE记录内部样本、原报告SHA和逐例比较。原始布局/完整内部报告保留于课程服务器的project/ml/initial_placement/experiments/benchmarks/；Git不提交原始训练数据、权重或完整坐标。

后续更接近0.7，需要改善全局接触树/分离拓扑或神经结构表示；当前局部SOCP固定了大部分拓扑，代理误差也限制安全互换。新增神经训练须仅训练划分，内部集只选择和验证，公开验收不可参与梯度。任何新算法先建版本，不能改已有测量源码。

## 文件介绍

- 各版本RESULTS.md：本表内部证据、正式状态、文件职责及局限。
- 各版本DESIGN.md / MODEL.json / INTERNAL_EVIDENCE.json：设计、冻结与原报告指纹。
- [fit_quality_proxies.py](../scripts/fit_quality_proxies.py)：3000训练拟合及1024内部验证。
- [benchmark_postprocess.py](../scripts/benchmark_postprocess.py)：固定内部布局的追加精修；神经输入只用于重建测试夹具。
- [benchmark_holdout.py](../scripts/benchmark_holdout.py)：完整输入/网络/合法化/输出成对求解。
- [test_shape_neighborhood.py](../tests/test_shape_neighborhood.py)：新增几何、代理与高精度接口检查。
- [TIMING_AND_SCORING.md](TIMING_AND_SCORING.md)：当前完整分数公式、各项和计时边界。

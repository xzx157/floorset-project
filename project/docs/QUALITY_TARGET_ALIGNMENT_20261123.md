# 统一质量目标与优化后预测

本轮针对 v012 暴露的两类错序分别处理：原始拓扑评分不能充分预测尺寸优化后的质量，输入代理 J 又与官方最终 Cost 不同。统一目标实现为 v013/v030，后续有界预测为 v014/v031，归档版本均保留。协议见 [RL_QUALITY_TARGET_V1.md](RL_QUALITY_TARGET_V1.md)，首轮模型及训练证据见 [MODEL.json](../ml/layout_refinement/experiments/versions/v013_calibrated_quality/MODEL.json)。

最终采用搜索后预测的 v015/v032。所有真实布局对照使用 GroupFlow 初值与冻结 v010 Actor，不代表本机缺少权重的 v020 Transformer + PPO 效果。

## 评分链修正

旧 J 是 `(1+.5*(W/Winput+A/Ainput))*exp(2*Vrel)`，而官方 R=1 成本使用 `max(W/Wref-1,0)`、`max(A/Aref-1,0)`，并将硬合法成本封顶为 9.999999。差异不只是参考尺度，额外常数还会改变几何与软违反的取舍。

新版本只从允许输入预测一次参考线长和面积，并在整题中固定。尺寸退火快筛、固定 room 的 warm/LP 候选比较、尺寸候选比较及最终选择共用官方 gap 形式。LP 内部仍是连续 wire/gap 代理，用来生成位置候选；其线性目标值不是最终官方质量。

最终成本由实际生成且通过硬检查的矩形重新计算，不能返回预测器的估计值，也不能误用旧几何后端的 J。目标 ID 显式更换为 `predicted_reference_gap/v1/...`，不与旧 `input_geometry/v1/...` 直接混比。

**采用官方公式不等于拥有隐藏参考值。** 训练集及当前公开验证文件均含参考标签，但它们不在求解器可读取的 solve 输入中。新增模型只用内部训练标签拟合，推理使用预测参考；内部验证与公开验收的真实参考只用于外部评分。本地质量固定 RuntimeFactor=1，实际耗时单列，不冒充比赛运行时间。

## 参考尺度模型

参考特征共 37 维，来自面积、连线/引脚、约束组、边界需求及允许已知的固定形状；不需要第一阶段 Transformer 权重或参考布局自由坐标。两个监督分别为参考线长与面积相对于输入尺度的对数。模型为标准化线性特征加 64 个固定随机 Fourier 特征的岭回归，CPU 两线程。

训练使用 500 个受审计内部训练分片、各固定八例，共 4,000 例。正则强度在训练分片分组留出中选择为 0.001，最后用全部训练行重拟合。384 个干净内部验证例只检验误差，不进入拟合或正则选择。

| 内部验证指标 | 参考线长 | 参考面积 |
|---|---:|---:|
| 新模型平均绝对相对误差 | **3.098%** | **0.428%** |
| 新模型 log RMSE | **0.041495** | **0.005448** |
| 训练常数基线 log RMSE | 0.090592 | 0.006473 |
| 原输入尺度 log RMSE | 1.197772 | 0.027382 |

参考模型固定 SHA-256 为 `37c349b1982dc3cd45afe2b16bf8b26e113b0eeaaa7b43c9991150ad4fe6fe2f`。原训练/验证划分及精确几何去重继续由 `LayoutDataset` 和审计清单检查。

## 优化后预测监督

另选 36 个内部训练题，六个规模各六题；独立内部验证题为六个规模各两题，共 12 题。每题先完成初始拓扑尺寸评价，再在最多 512 个新编码中混合选取快分靠前、Actor 先验靠前和其他分位的八个不同几何候选。候选池并非全部可能拓扑。

得到 288 个训练候选和 96 个内部验证候选，全部完成 **517 次尺寸试探、16 次 LP**，全部有经过硬检查的优化布局。采集单次评价软上限为 20 秒，失败和截断检查保留；本批没有失败或截断。6144 次 LP 是这些候选标签的总量，不包括各题的初始尺寸评价。

61 维精评前观测包括输入、候选原始几何/编码与软违反，以及候选相对于已完成初始尺寸结果的差异。监督为优化后线长、面积相对于原始值的对数变化，以及软违反率变化。原始快分没有被当成训练标签；当前候选的优化结果和真实参考也没有进入预测输入。

正则强度和预测混合系数在训练题内分组选择，每个规模整题留出一题，共六题；同题八个候选不能拆到两边。选择损失为真实官方 Cost 的 `exp(N/12)` 加权 top1 遗憾加一半 top3 遗憾。选中正则 0.001、预测权重 1.0，再用全部 288 个训练候选拟合，内部验证 96 个候选不更新参数。

预测器将三个优化后组件合成为潜在完整优化成本，只用于前沿和入围排序。Actor 的 13/36 维观测及尺度不变，原差分奖励 Critic 未被用作绝对质量网络。模型 SHA-256 为 `7369e21e49b314ffff93efd632f0e2a5c0bd7a88407a7cb3223c94173311bdcf`。

### 独立候选池结果

遗憾是按预测顺序入围后，实际最优成本与该池内真实最优成本之差；它不是相对全局最优的差距。每池只有八个候选，top6 遗憾三种方法均为零，不能据此证明六候选入围有额外收益。

| 12 题 / 96 候选 | 原 J 快分 | 校准后的原始快分 | 优化后预测 |
|---|---:|---:|---:|
| 官方加权 top1 遗憾 ↓ | 0.100203 | 0.100203 | **0.068459** |
| 官方加权 top3 遗憾 ↓ | 0.048504 | 0.048504 | **0.035351** |
| 未加权 top1 遗憾 ↓ | **0.051154** | **0.051154** | 0.052329 |
| 平均 Spearman ↑ | **0.632937** | 0.628968 | 0.571429 |
| 两两排序准确率 ↑ | **75.89%** | 75.60% | 71.43% |

预测使官方加权 top1/top3 遗憾分别下降 **31.68% / 27.12%**，但未加权指标和整体排序并未改善。它更符合本轮优先减少高权重大题首选错误的目标，不能声称所有排序指标都有提升。

| 优化后组件预测 RMSE ↓ | 将原始值当作优化后值 | 训练模型 |
|---|---:|---:|
| log 线长变化 | 0.103766 | **0.051131** |
| log 面积变化 | 0.146309 | **0.131744** |
| 软违反率变化 | **0.055918** | 0.061864 |

软违反预测仍较弱，采集分布也只覆盖有限拓扑。推理余时常不足以完成标签对应的全部搜索，完整优化潜力预测不能视为任意短预算下的精确质量预测。

## 最终选择的隔离复核

在上轮已保存的 24 组配对布局上，每题取原八候选调度与 v012 最终返回的两个实际布局，固定候选、只更换最终评分。旧 J 出现两次错选，新目标将其修正为零；对应候选池的加权成本从 4.970210 降至 4.940652，与池内真实最优选择一致。这是选择规则复核，**不是完整重新求解的成绩**。

| 规模 / 内部索引 / 种子 | 候选 | 旧 J | 校准成本 | 真实官方 Cost |
|---|---|---:|---:|---:|
| 40 / 4 / 0 | 原八候选结果 | **3.165468** | 2.379981 | 2.289161 |
| 40 / 4 / 0 | v012 结果 | 3.174542 | **2.321984** | **2.237473** |
| 120 / 87 / 0 | 原八候选结果 | 8.009398 | **6.876804** | **6.809170** |
| 120 / 87 / 0 | v012 结果 | **7.970964** | 7.024738 | 6.956804 |

120 模块例的预测成本仍有绝对误差，但已经恢复正确选择方向。只有两个历史返回布局，不能将零错选外推为所有候选或所有新题都不会错序。

## 完整限时布局对照

第一轮同一 GroupFlow 初值与冻结 Actor，六个规模各两题、两个种子，共 24 组配对；方法顺序轮换、CPU 两线程顺序运行，二阶段软 10 秒和几何调用上限均相同。官方参考仅在求解后打分，参考布局不进入策略。所有方法均 24/24 硬合法。

| 第一轮方法 | 官方 R=1 加权 Cost ↓ | 对原八候选胜 / 平 / 负 | 平均组件 solve 秒数 | LP 总数 |
|---|---:|---:|---:|---:|
| 原 v010 八候选调度 | 4.951436 | — | **7.096** | 1,904 |
| v012 拓扑快筛 | 4.606764 | 21 / 2 / 1 | 10.625 | 2,149 |
| 统一目标，校准原始快分 | **4.485326** | **23 / 1 / 0** | 10.603 | 2,086 |
| 统一目标，优化后回归预测 | 4.682104 | 20 / 4 / 0 | 10.568 | 2,065 |

统一目标相对同轮 v012 Cost 下降 **2.636%**。首轮回归器虽然在独立候选池的加权入围遗憾上改善，在完整搜索中却比校准原始快分差，因此 v030 在公开验收前固定关闭它。73 项检查通过不等于模型带来布局收益。

| 模块数 | 原八候选 | v012 | 校准原始 | 回归预测 |
|---:|---:|---:|---:|---:|
| 21 | 3.624852 | **3.005095** | 3.377942 | 3.018432 |
| 40 | 2.727663 | 2.655292 | 2.661620 | **2.579622** |
| 60 | 3.393960 | **3.151617** | 3.174071 | 3.154310 |
| 80 | 2.747099 | 2.538287 | **2.490597** | 2.625444 |
| 101 | 2.630138 | 2.540234 | **2.524012** | 2.625125 |
| 120 | 5.520283 | 5.117499 | **4.970569** | 5.191155 |

与上轮不同，本轮同一个冻结 v012 也从上轮 4.970465 变为 4.606764，实际 LP 和搜索量明显增加。限时算法受运行负载影响，不能把跨轮差值全部归因于新增模型；以上结论使用本轮配对对照。模型加载和官方评分不计入组件 solve，初值生成时间为同题共享测量；实际计算量并非等 LP 或等秒数。

首轮完整汇总 SHA-256 为 `6814ff99fb9ee03fa362ae837d04c5da900e89b7097bbd0171f8c7940ee4a649`。

### 有界预测的第二轮

训练候选深度最高 8，完整图搜索能到 12 层以上。60 模块内部索引 76、种子 0 中，回归器为入围者预测约 2.64，真实尺寸精评约为 3.77；该候选完成了全部 517 次尺寸试探和 16 次 LP，因此误差不能归因于尺寸评价截断。该轮结果及权重保留。

v014 使用 64 棵 bootstrap 随机阈值树，叶子预测是训练目标平均，避免超出训练目标范围的线性外推。仍用原训练/验证候选，不新增 LP 标签；树深 3、最小叶子 16、预测混合 1、树间成本标准差惩罚 1 均由相同的六个留出训练题选择。分歧惩罚是启发式，不是经覆盖率标定的置信区间。

| 独立候选验证 | 将原始值当作优化后值 | 首轮回归 | 有界树 |
|---|---:|---:|---:|
| log 线长变化 RMSE ↓ | 0.103766 | 0.051131 | **0.039282** |
| log 面积变化 RMSE ↓ | 0.146309 | 0.131744 | **0.065024** |
| 软违反率变化 RMSE ↓ | 0.055918 | 0.061864 | **0.037140** |
| 官方加权 top1 遗憾 ↓ | 0.100203 | **0.068459** | 0.097232 |
| 平均 Spearman ↑ | **0.628968** | 0.571429 | 0.615079 |

树模型三个组件误差均更低，也改善了回归器的整体排序，但没有在有限池的加权首选遗憾上超过首轮回归。组件准确度与闭环搜索表现继续分别检验。树模型 SHA-256 为 `b7f1069b1fae8ed70d6dfb0d25bf00aa79f9bf19610b99d28ab573532548c23a`。

| 第二轮，24 组配对 | 加权 Cost ↓ | 对校准原始胜 / 平 / 负 | 平均组件 solve 秒数 | LP 总数 |
|---|---:|---:|---:|---:|
| 校准原始前沿 | **4.496302** | — | 9.645 | 2,325 |
| 有界预测前沿 | 4.678209 | 9 / 4 / 11 | 9.697 | 2,334 |

两组均 24/24 硬合法，有界预测前沿的 Cost 仍回退 4.046%，所以 v031 保留为实验，未采用为推荐入口。误差有界与组件 RMSE 更低都不能代替闭环收益。该轮汇总 SHA-256 为 `d146d5fe3b1665bcd4f53862764972e19e536f8fa4be76cda93a4c864d1cb090`。

### 搜索后再预测入围

监督采集使用校准原始分与 Actor 产生候选，预测器主导前沿却会改变它自身的候选分布。v015 恢复原始校准分和 Actor 构图，仅在搜索结束后对至多 24 个不同几何候选批量预测；六个入围名额中优先保留一个原始最好候选，一个给 Actor，其余按预测排序。不会因预测器乐观而不断扩展同一区域，预测也不修改缓存的原始分数。池规模与深度覆盖仍与训练有差异，不能声称消除了所有分布偏移。

| 第三轮，24 组配对 | 加权 Cost ↓ | 对校准原始胜 / 平 / 负 | LP 总数 |
|---|---:|---:|---:|
| 校准原始评分 | 4.825439 | — | 2,150 |
| 搜索后预测排序 | **4.757873** | **6 / 15 / 3** | 2,157 |

所有结果均硬合法，汇总改善 1.400%。但 120 模块内部索引 42、种子 0 中，两组实际完成 18 / 29 次 LP，可用搜索时间也明显不同；因此不能把这部分差值全部归功于预测。随后追加固定算量复核。

### 固定拓扑池与固定精评次数

选择四个已见内部验证题、搜索种子 0，将快评编码数固定为 512，尺寸评价固定为包含初始的七次，允许足够墙钟完成全部尺寸搜索。每次仍 517 个尺寸试探、16 次 LP；总墙钟上限 180 秒、单 LP 上限 2 秒，仅用于隔离计算量，不作为 10 秒部署成绩。

两组实际拓扑缓存及规范原始几何的 SHA-256 逐题完全一致，各题均完成 **112 次 LP / 3,619 次尺寸试探**，总量均为 **448 / 14,476**。只改变入围候选、顺序及其对应的尺寸种子分配。

| 模块数 / 内部索引 | 校准原始 | 搜索后预测 |
|---|---:|---:|
| 21 / 39 | 3.809355 | 3.809355 |
| 101 / 42 | 2.212999 | **2.187490** |
| 120 / 87 | 6.286997 | **6.265618** |
| 120 / 42 | 4.075883 | 4.075883 |
| 官方规模加权 | 4.904979 | **4.892912** |

四题为 **2 胜 / 2 平 / 0 负**，加权 Cost 下降 **0.2460%**。这支持搜索后排序具有小幅独立收益，不能外推为全体样本或多种子保证。四个题及该内部池有长期开发复用，不能称为盲测。

据此在公开验收前冻结 [v015 SELECTION.json](../ml/layout_refinement/experiments/versions/v015_deferred_quality/SELECTION.json)，PPO 路线采用 v032 的保守使用方式。v030 保留目标统一的对照，v013/v014 预测主导前沿的失败原型保留。第三轮的 1.400% 和固定算量的 0.2460% 分别报告，不混作一个收益估计。

## 检查与公开验收

81 项不同的组件及回归测试通过，其中本轮新增 20 项，覆盖官方公式的零 gap/封顶、已观察到的软违反与几何错序、固定参考目标 ID、尺寸/几何目标一致、自由参考坐标隔离、原 Actor 观测不变、预测上下文、树输出范围、原始前沿分不变、只在入围时预测和最终实际评分等合同。

v030（统一目标）、v031（预测前沿实验）、v032（搜索后预测）分别在冻结后通过统一公开入口 0 / 49 / 99：各 3/3 硬合法、无重叠/面积/固定尺寸违反，保存坐标重评分一致。

| 入口 | 三题加权本地 R=1 Cost | 采用状态 |
|---|---:|---|
| v030 | 3.990251 | 统一目标的对照入口 |
| v031 | 3.646039 | 内部回退，保留实验 |
| v032 | 3.866011 | 依据公开前内部证据采用 |

公开集只做基本接口与合法性验收，没有用这三个公开分数反向选择算法。v031 公开三题较低不改变先前内部回退和预先冻结的选择。上述不是全 100 例结论，更不是比赛分。

v032 三题完整 solve 为 6.883 / 9.576 / 15.962 秒，其中包括 GroupFlow；部署二阶段预算仍为软 10 秒。三个入口的配置、摘要和诊断位于各自 runs/，源码、权重、内部与公开汇总指纹见第二阶段 v013/v014/v015 的 VALIDATION.json。没有依据公开结果修改模型、预算或代码。

## 来源与复现

源码入口为 [v013 search.py](../ml/layout_refinement/experiments/versions/v013_calibrated_quality/search.py)，尺寸与几何分开传递同一目标，不修改归档源码或用全局 monkeypatch 切换目标。官方入口为 [v030 my_optimizer.py](https://github.com/xzx157/floorset-project/blob/b036e0d0e45362270e3d5bbb729bf3ed556ee33c/project/ml/initial_placement/experiments/versions/v030_calibrated_quality/my_optimizer.py)。

从仓库根目录 PowerShell 使用本机环境、顺序两线程执行。每次改用尚不存在的模型/报告/输出路径；以下命令展示训练与验证职责，重新采集后需要相应调整后续输入路径：

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
& .\project\.venv\Scripts\python.exe -B -X utf8 -m project.scripts.fit_layout_quality_references --output project/ml/layout_refinement/experiments/versions/v013_calibrated_quality/checkpoints/references_recheck.npz --report project/ml/layout_refinement/experiments/benchmarks/references-recheck/report.json
& .\project\.venv\Scripts\python.exe -B -X utf8 -m project.scripts.collect_post_sizing_quality --references project/ml/layout_refinement/experiments/versions/v013_calibrated_quality/checkpoints/references_recheck.npz --split training --per-scale 6 --sample-seed 20261211 --output-dir project/ml/layout_refinement/experiments/benchmarks/post-training-recheck
& .\project\.venv\Scripts\python.exe -B -X utf8 -m project.scripts.collect_post_sizing_quality --references project/ml/layout_refinement/experiments/versions/v013_calibrated_quality/checkpoints/references_recheck.npz --split validation --per-scale 2 --sample-seed 20261212 --output-dir project/ml/layout_refinement/experiments/benchmarks/post-validation-recheck
& .\project\.venv\Scripts\python.exe -B -X utf8 -m project.scripts.fit_post_sizing_quality --training project/ml/layout_refinement/experiments/benchmarks/post-training-recheck --validation project/ml/layout_refinement/experiments/benchmarks/post-validation-recheck --output project/ml/layout_refinement/experiments/versions/v013_calibrated_quality/checkpoints/post_recheck.npz --report project/ml/layout_refinement/experiments/benchmarks/post-fit-recheck/report.json
& .\project\.venv\Scripts\python.exe -B -X utf8 -m project.scripts.fit_bounded_post_quality --training project/ml/layout_refinement/experiments/benchmarks/post-training-recheck --validation project/ml/layout_refinement/experiments/benchmarks/post-validation-recheck --previous-model project/ml/layout_refinement/experiments/versions/v013_calibrated_quality/checkpoints/post_recheck.npz --output project/ml/layout_refinement/experiments/versions/v014_bounded_quality/checkpoints/forest_recheck.npz --report project/ml/layout_refinement/experiments/benchmarks/forest-fit-recheck/report.json
& .\project\.venv\Scripts\python.exe -B -X utf8 -m project.scripts.benchmark_calibrated_quality --references project/ml/layout_refinement/experiments/versions/v013_calibrated_quality/checkpoints/references_recheck.npz --post-model project/ml/layout_refinement/experiments/versions/v013_calibrated_quality/checkpoints/post_recheck.npz --split validation --per-scale 2 --seeds 0 1 --modes periodic8 guided64 calibrated predicted --output-dir project/ml/layout_refinement/experiments/benchmarks/quality-validation-recheck
& .\project\.venv\Scripts\python.exe -B -X utf8 -m project.scripts.benchmark_deferred_quality --references project/ml/layout_refinement/experiments/versions/v013_calibrated_quality/checkpoints/references_recheck.npz --post-model project/ml/layout_refinement/experiments/versions/v013_calibrated_quality/checkpoints/post_recheck.npz --bounded-model project/ml/layout_refinement/experiments/versions/v014_bounded_quality/checkpoints/forest_recheck.npz --split validation --per-scale 2 --seeds 0 1 --modes calibrated deferred --output-dir project/ml/layout_refinement/experiments/benchmarks/deferred-validation-recheck
```

已有本机冻结权重时，直接复核固定算量和官方入口即可，分别使用新输出目录及自动新快照：

```powershell
& .\project\.venv\Scripts\python.exe -B -X utf8 -m project.scripts.ablate_deferred_quality --output-dir project/ml/layout_refinement/experiments/benchmarks/deferred-fixed-work-recheck
& .\project\.venv\Scripts\python.exe -B -X utf8 project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v032_deferred_quality/my_optimizer.py --case-ids 0 49 99 --threads 2 --require-feasible
```

实际完整输出位于本地 `experiments/benchmarks/calibrated-quality-references-20261123/`、`post-sizing-quality-training-r2-20261123/`、`post-sizing-quality-validation-20261123/`、`post-sizing-quality-fit-20261123/`、`calibrated-selection-replay-20261123/` 和 `calibrated-quality-validation-20261123/`。配置、来源、样本选择、全量候选指标、预测结果和坐标分别保留。Git 仅记录源码、方案、模型元数据与摘要。

首次采集在第一个候选前遇到列表/ndarray 交接错误；已在采集器边界修正，原配置、脚本和失败记录保存在 `post-sizing-quality-training-20261123/`，没有覆盖该目录或删除算法失败样例。

# v067 局部 ECBL 房间的动作价值学习

目标是在 v159 完成后进一步降低布局和含时 Cost。沿用 v003 的 ECBL 编解码、v050 的参考坐标墙图和 v048 的拟合 Q 学习思路。在末端剩余的贴边或分组违反附近，尝试局部房间交换、空房间插入和重划相邻房间。原布局始终可用。保留原编号、预放置、固定尺寸和同形约束，按实际几何验收。学习负责选择下一步局部动作，不重复运行整套 Transformer。

训练仅使用审计后的内部训练分片及其布局扰动。策略从执行动作产生的奖励、后继状态和剩余预算估计折扣回报。每次尝试一步，解码房间和固定尺寸后，在限定区间求解局部偏移线性规划。推理按轮末合法候选更新最优值，并与相同动作和预算下的规则策略对照。公开集只在冻结后使用。有效动作稀疏、离线数据的状态分布和额外搜索时间都可能抵消收益。

## 有限步数的房间搜索

沿用 v3 的原始几何和历史最优解分离原则。这里用一个固定根节点的搜索图，所有后继拓扑都从 v159 的合法布局生成，每个分支只有一个拓扑动作。失败时保留根布局，状态中的可选集合删除已探测动作，剩余步数减一。第一次通过验收即终止。与 v003 单路径 PPO 不同，这是独立的离线拟合 Q 策略，使用私有接口和 `ecbl_room_q/v1` 权重，不改变已有交接或 SearchResult 协议。

1. `rooms.py` 直接用 v050 由 ECBL 角列表和墙图解码的真实、空白房间。按未满足的边界或跨连通分量接触面选宿主，最多考虑 10 个目标、96 个动作。规则按距离、面积匹配、相邻性和破坏现有约束的风险排序。两种策略使用同一候选池。
2. 删除目标及可移动的宿主，沿两轴合并空白条带。空房直接插入，已有占用时把宿主移入原房间或切分剩余空间。预放置块不动，固定外形和 MIB 成员不改变尺寸。其余可变尺寸块沿接触方向选接近原尺寸的可行形状，面积取目标的 0.99001 倍。固定房间、尺寸和接触等式后，按块依次求解局部曼哈顿距离 LP。其他块坐标固定时，各轴最优解是关联端点的加权中位数截到偏移区间。双块情形只做一次交替求解。
3. `search.py` 检查非负、无重叠、面积、锚点及三类软违反。要求每类违反不增加、总数严格减少，并通过 v020 的 `quality_bound`。该比值取线长比、包围盒面积比和 1 的最大值，再乘违规相对值变化的指数因子。它用于保护布局质量，未计入运行时间。
4. `policy.py` 以 24 维几何、类型、约束和相邻特征，加上未尝试替代动作的均值和交互项，拟合每种剩余预算的线性 Q 函数。成功奖励为 `100 × (1 − bound)`。失败奖励为 −0.01，尚有其他动作和步数时加上 0.9 倍后继可行动作的最大 Q 值，裁剪到可达回报范围。用完整动作集合与随机失败前缀构造转移，按剩余步数从 1 到 12 递推。无验证集标签参与拟合。

## 选型与复核

`collect.py` 固定 v159 初值，`data.py` 复核分片、样例身份与合法性，`train.py` 执行训练动作并拟合。初测用 144 个训练初值和 288 个扰动布局，5 步策略在 72 题内部验证集只改进 1 题。原始 144 题训练的 12 步策略改进 2 题。扩大到 432 题并关闭扰动后，77 个有效菜单中共有 5388 个候选，执行后 201 个通过验收，涉及 28 个可改善初值。开发集 12 步和 24 步均改善 4 题，选择耗时较低的 12 步并冻结。开发集上 144 题模型的加权布局 Cost 略低，但命中覆盖较少。

`evaluate.py` 复用相同输入和 v159 初值，交替调用同预算规则与学习策略，按首次命中停止。132 题内部验证集复核中剔除与开发集重复的 7 个样例组，剩余 **125 题** 与本轮训练、开发无交集。28 题仍有贴边或分组违反。

| 方法 | 加权布局 Cost | 含时估计 | 改善题数 | 追加耗时合计 |
|---|---:|---:|---:|---:|
| v159 | 1.197710 | 0.853977 | 0 | 0 |
| 同预算规则 | 1.193546 | 0.851468 | 7 | 0.199 秒 |
| 拟合 Q | 1.195367 | 0.852772 | 6 | 0.220 秒 |

三组均为 125 题硬合法且坐标非负。学习策略相对 v159 没有布局退化，独立复核中规则平均更好。收益主要能归因于新增房间动作，学习排序的优势尚未复现。含时估计把实测增量加到原 solve 耗时，按模块数匹配 Alpha 中位时间并乘 0.261023，未计模型加载。这里独立解码房间，正式入口能复用原有墙图。完整统计含开发时的负结果，见 [TRAINING.json](TRAINING.json)。

## 本地复现

从仓库根目录使用已有 CPU 依赖和 v020 权重。仓库跟踪 v160 使用的 [larger12.npz](checkpoints/larger12.npz)，可直接加载。完整初值、日志和其他检查点仅保存在本机。复训时使用 `runs/` 下的新目录，已有权重或报告不会被替换。第一阶段有墙钟预算，重采初值时结果和检查点指纹可能有小幅差异。

```powershell
$py = ".\project\.venv\Scripts\python.exe"
$env:FLOORSET_DEVICE = "cpu"
$env:FLOORSET_CLARABEL011_PATH = (Resolve-Path "project/.tmp-v157-deps/clarabel").Path
$env:NUMBA_CACHE_DIR = (Resolve-Path "project/.tmp-v157-cache").Path
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = "2"
$m = "project.ml.layout_refinement.experiments.versions.v067_ecbl_room_q"
$d = "project/ml/layout_refinement/experiments/versions/v067_ecbl_room_q"
$r = "$d/runs/replay"
& $py -B -X utf8 -m "$m.collect" training --seed 2026121603 --per-scale 36 --output "$r/larger"
& $py -B -X utf8 -m "$m.collect" validation --seed 2026121602 --per-scale 6 --output "$r/dev"
& $py -B -X utf8 -m "$m.collect" validation --seed 2026121604 --per-scale 11 --output "$r/check"
& $py -B -X utf8 -m "$m.train" --starts "$r/larger" --augment 0 --budget 12 --policy "$r/larger12.npz" --output "$r/train.json"
& $py -B -X utf8 -m "$m.evaluate" --starts "$r/check" --policy "$r/larger12.npz" --output "$r/check.json"
```

复训权重写入本次运行目录，v160 仍读取 `checkpoints/larger12.npz`。全新工作区需先准备 v020 权重、单独的 Clarabel 0.11.1 包目录和可写的 Numba 缓存目录。上述评测脚本输出全部 132 题。复核表按 `group` 排除 `dev/starts.json` 中的组后，使用 `evaluate.summarize` 重新聚合。官方公开验证集结果和本机求解环境见 [v160](../../../../initial_placement/experiments/versions/v160_ecbl_room_q/DESIGN.md)。

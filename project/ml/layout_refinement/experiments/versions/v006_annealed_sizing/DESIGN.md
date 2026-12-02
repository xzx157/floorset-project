# ECBL 固定拓扑尺寸退火

每次评价一个 ECBL 拓扑时，从第一阶段的参考宽高开始。在保持面积的 `z = 0.5 log(w/h)` 空间做模拟退火。固定尺寸和预放置模块使用输入几何。相同 MIB 组内目标面积相同的自由模块作为一个单元。每轮打乱单元顺序并逐个提出改动，下一轮重新打乱，避免预算集中于 ECBL 序列开头。提案幅度随退火进程缩小。

先执行原版的五次尺寸试探及位置 LP，保留最佳合法解并从其尺寸开始退火。退火最多再尝试 512 套尺寸。每套尺寸用墙约束 DAG 重解码，并对投影到 room 内的实际块计算代理代价。以 `log(J)` 为能量，初温 0.08，终温 0.002，使用指数降温和 Metropolis 接受规则。单次评价累计至多 16 次位置 LP。根据退火期间已解码布局的代价挑选其余入围尺寸，经完整 room 校验、LP 和硬约束复核后，以最终矩形的代理代价择优。

快速评分复用相同代理公式，向量化计算 Boundary 和分组接触，再对接触图计连通分量。快速评分与位置优化后的代价可能出现次序差异。各拓扑评价按余下轮数或步数分配剩余时间。可做退火时，原版试探最多使用该次评价的 30% 时间，随后将 60% 的余时用于提案，其余留给入围 LP。退火和外层拓扑采样各自使用独立的随机数。相同步数处的尺寸搜索种子不受前面评价次数影响。

训练仍在起点和每步后评价。推理评价初始拓扑及各轮末拓扑，允许直接输出同一拓扑的优化结果。PPO 下一步继续读取按参考宽高解码的状态。继承 MIB 分组、固定 room 几何接口及原策略权重格式。默认推理总预算仍为 10 秒，单次 LP 上限 1 秒。诊断记录提案数、访问比例、劣解接受数与 LP 次数。

内部验证用同一初值比较固定拓扑下的原五次尺寸搜索和退火，以及冻结 PPO 权重下的完整推理。质量使用官方公式并固定 `RuntimeFactor=1`，时间包含所有求解步骤。

## 复现

在仓库根目录运行，输出使用新路径。

```powershell
$annealPython = '.\project\.venv\Scripts\python.exe'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
& $annealPython -B -X utf8 -m project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.validate --internal-data project/ml/initial_placement/data/transformer --checkpoint project/ml/layout_refinement/checkpoints/v005_groupflow_formal_20261123.npz --output project/.tmp-annealed-sizing/internal_validation.json
```

`AnnealingConfig.proposals` 和 `lp_trials` 分别调整退火提案和 LP 上限。内部对照的 `--fixed-seconds` 指定固定拓扑的单次尺寸评价预算，`--seconds` 指定完整第二阶段预算。接口校验使用 [v025](https://github.com/xzx157/floorset-project/blob/b036e0d0e45362270e3d5bbb729bf3ed556ee33c/project/ml/initial_placement/experiments/versions/v025_groupflow_annealed/DESIGN.md)。

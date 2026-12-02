# 先充分评价初始拓扑，再搜索

第二阶段沿用 v007 权重与近零温尺寸评价。进入阶段后，先对 GroupFlow 编码所得的初始拓扑运行一次完整评价。评价可使用当前剩余的总时间和至多 16 次位置 LP，512 个额外尺寸提案及其他设置从检查点读取。合法的最优布局与 GroupFlow 原布局按代理代价择优，作为随后搜索的保底。

搜索以已执行尺寸评价中最长的一次耗时估计下一次需求，同时给下一次预留完整的 LP 次数。余下时间可用来执行至多八个 PPO 拓扑动作。用已执行动作的最长耗时判断下一步是否还来得及，接近预留时间时在已经走到的拓扑处结束短轮。对该拓扑使用当前能用的整段余时做尺寸评价，并更新历史最佳合法布局。任何新评价启动时都须有足够的预留时间和 LP 次数。实际完成次数仍受当前拓扑的可行性、单次 LP 限时和整段限时影响。

策略始终读取参考宽高下的 ECBL 状态。训练通过既有 v006 逐步评价路径执行。新版推理中将拓扑步数或轮数设为零，可以只运行初始拓扑评价。诊断记录各次评价的可用时间、实际耗时、提案数和 LP 次数。方差大的原生求解调用可能略超墙钟，已按剩余时间传递原生限时。

用同一批内部验证初值和同一权重比较原均分预算、新预算与固定拓扑。默认第二阶段限时 10 秒，官方公式固定 `RuntimeFactor=1`。另在 120 块用例上以 30 秒配额核对次序和尺寸评价的完成情况。

## 本机复现

从仓库根目录执行，输出使用新路径。

```powershell
$layoutPython = '.\project\.venv\Scripts\python.exe'
$layoutData = 'project/ml/initial_placement/data/transformer'
$layoutWeights = 'project/ml/layout_refinement/checkpoints/v007_groupflow_annealed_20261123.npz'
$layoutEntry = 'project.ml.layout_refinement.experiments.versions.v008_sizing_first.validate'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
& $layoutPython -B -X utf8 -m $layoutEntry --internal-data $layoutData --checkpoint $layoutWeights --output project/.tmp-sizing-first/internal_10s.json
& $layoutPython -B -X utf8 -m $layoutEntry --internal-data $layoutData --checkpoint $layoutWeights --blocks 120 --seconds 30 --output project/.tmp-sizing-first/large_30s.json
```

官方运行入口见 [v027](https://github.com/xzx157/floorset-project/blob/b036e0d0e45362270e3d5bbb729bf3ed556ee33c/project/ml/initial_placement/experiments/versions/v027_groupflow_sizing_first/DESIGN.md)。

## 取消总时限的拓扑对照

`topology_ablation.py` 让 v007 在参考宽高下走完默认 8 轮，每轮 8 步。初始拓扑和各轮末都用同一套 v006 尺寸评价，完成至多 517 次尺寸试探和 16 次位置 LP。拓扑和尺寸搜索都取消墙钟限时。几何接口要求有限的单次 LP 时限，因此保留 60 秒保护值。触发该限制时实验报错。

固定拓扑组共享初始评价。此后每到一个 PPO 轮末，固定组用相同随机种子在初始拓扑独立再跑一次尺寸搜索，两组尺寸评价次数相同。返回布局按代理代价选择，官方公式得分用于事后比较，固定 `RuntimeFactor=1`。

继续使用上面的 PowerShell 变量，执行下面一行。终端逐例输出 Cost，JSON 另存每次尺寸评价及总分。

```powershell
& $layoutPython -B -X utf8 -m project.ml.layout_refinement.experiments.versions.v008_sizing_first.topology_ablation --internal-data $layoutData --checkpoint $layoutWeights --output project/ml/layout_refinement/experiments/benchmarks/topology-recheck/internal_24.json
```

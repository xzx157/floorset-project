# v058 同题完整 A 实耗对照

12 个规模各四道内部验证题，复用第一次实验的题组和种子。每个配对只运行一次冻结 v020 Transformer 与合法化器。直接 A 保留原 v020 求解参数，其单题实耗是两条 raw 路线的共同上限。交替执行两个 raw 几何分配，共用一次快速拓扑结果并分别计入同一笔耗时。[逐题报告](runs/20261126_internal_48/summary.json)

| 方法 | 加权 Cost ↓ | 较直接 A 胜 / 平 / 负 | 拓扑与几何秒数 | 完整 solve 秒数 | A 调用 |
| --- | --- | --- | --- | --- | --- |
| **直接完整 A** | **1.235440080** | — | 27.676 | 73.306 | 48 |
| raw + 原布局和三个快速 A 候选 | 1.290153266 | 4 / 10 / 34 | 27.634 | 73.263 | 174 |
| raw + 原布局和一个较长 A 候选 | 1.251407740 | 5 / 11 / 32 | 27.586 | 73.216 | 90 |

三组均 48/48 硬合法。共同上限合计 27.676 秒，各组实际拓扑与几何总时长的最大差为 0.090 秒。三候选 Cost 高 4.43%，按规模分层配对 bootstrap 的 95% 区间为 +1.25% 至 +7.64%。一个候选 Cost 高 1.29%，区间为 +0.18% 至 +2.54%。

两条 raw 路线各完成 2,016 次快评，拓扑耗时合计 7.135 秒，占共同预算约 26%，六题的预放置锚点无法编码为当前 ECBL。每次可在剩余预算内执行原布局 A。时间截止后的不可分割开销仍计入实际用时。三候选 27 题单题微超时，累计 96.5 毫秒，最大 13.7 毫秒。单候选 20 题微超时，累计 70.8 毫秒，最大 16.5 毫秒。两组保留在截止前已验收的几何改进。

单候选组按加权贡献最大的三项损失均输出了该组的原布局 A，说明分走几何预算就可能造成代价。两种分配在本批题上的总实耗近似，完整 A 保留了更多几何优化时间。选择直接完整 A 作为 v045 冻结入口。[冻结决定](../../../../initial_placement/experiments/versions/v045_measured_geometry_budget/SELECTION.json)

## 复现

```powershell
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
$module = 'project.ml.layout_refinement.experiments.versions.v058_measured_geometry_budget'
$base = 'project/ml/layout_refinement/experiments/versions/v058_measured_geometry_budget'
$run = Get-Date -Format 'yyyyMMdd_HHmmss'
& ./project/.venv/Scripts/python.exe -B -X utf8 -m "$module.audit" --output "$base/runs/internal48_$run/summary.json"
```

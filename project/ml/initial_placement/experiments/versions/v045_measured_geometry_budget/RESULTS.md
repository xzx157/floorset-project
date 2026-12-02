# v045 完整 A 官方验收

同合法化起点的 48 道内部验证题上，完整 A 的加权 Cost 为 **1.235440080**，raw 单候选和三候选分别为 **1.251407740** 和 **1.290153266**。三组拓扑和几何实耗为 27.59–27.68 秒。按内部结果冻结直接完整 A，保留原 v020 QP 与共享形状参数。[按题等预算比较](../../../../layout_refinement/experiments/versions/v058_measured_geometry_budget/RESULTS.md) · [冻结指纹](SELECTION.json)

CPU 两线程、种子 20261011。0、49、99 三题基本验收通过。冻结后运行官方全部 100 题，**100/100** 硬合法且坐标重评分一致，官方本地 R=1 加权 Cost 为 **1.034169804**，完整 solve 合计 **91.837 秒**。[官方百题逐题报告](runs/v045_measured_geometry_budget__my_optimizer__cases_all100__20261126_025602_866482_seed20261011/summary.json)

同机归档的原 v020、v039、v042 加权 Cost 分别为 1.036865519、1.034086964、1.041566908。v045 执行和原 v020 相同的完整几何优化步骤。各次官方独立运行带有墙钟限时求解波动，判断拓扑预算分配使用共享合法化起点的内部配对。[同机参照](../v043_topology_rollout_q/RESULTS.md)

```powershell
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
& ./project/.venv/Scripts/python.exe -B -X utf8 project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v045_measured_geometry_budget/my_optimizer.py --all --require-feasible
```

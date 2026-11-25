# GroupFlow + 初始拓扑优先的 PPO

完整 solve 由 GroupFlow 首阶段和 v008 的优先尺寸评价、剩余时间拓扑搜索组成。冻结的 v007 权重、尺寸配置、10 秒第二阶段总预算及官方七参数保持一致。记录初始尺寸阶段、后续拓扑和整体求解开销。[预算设计](../../../../layout_refinement/experiments/versions/v008_sizing_first/DESIGN.md)

从仓库根目录执行官方公开验证基本用例。

```powershell
& '.\project\.venv\Scripts\python.exe' -B -X utf8 project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v027_groupflow_sizing_first/my_optimizer.py --case-ids 0 49 99 --threads 2 --require-feasible
```

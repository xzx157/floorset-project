# v025 GroupFlow + PPO + 尺寸退火

第一阶段用 GroupFlow 生成合法初值，第二阶段使用 v005 GroupFlow 微调所得的冻结策略和 v006 尺寸搜索。推理采用每轮 8 个拓扑动作、连续 4 轮未改善停止、最多 64 步及 10 秒第二阶段预算。初始拓扑和轮末拓扑均执行退火尺寸搜索，尺寸与位置结果用于选解。

本机检查点由 [CHECKPOINTS.json](CHECKPOINTS.json) 声明。完整 solve 计时包含 GroupFlow、交接、拓扑动作和所有尺寸及位置试探。算法原理与内部验证见 [尺寸退火设计](../../../../layout_refinement/experiments/versions/v006_annealed_sizing/DESIGN.md)。

从仓库根目录运行官方公开验证基本用例。

```powershell
& '.\project\.venv\Scripts\python.exe' -B -X utf8 project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v025_groupflow_annealed/my_optimizer.py --case-ids 0 49 99 --threads 2 --require-feasible
```

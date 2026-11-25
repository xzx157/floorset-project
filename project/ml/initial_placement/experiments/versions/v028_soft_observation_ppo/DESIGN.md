# GroupFlow + 完整软约束观测 PPO

沿用 v027 的 GroupFlow 初值、初始尺寸优先和 10 秒第二阶段总预算，改用 [v010 观测与策略](../../../../layout_refinement/experiments/versions/v010_soft_observation/DESIGN.md)。Critic 使用 13 维状态，Actor 使用每候选 36 维特征；Boundary、Grouping、MIB 及总软违反率和候选变化都直接可见。

## 文件

- `my_optimizer.py`：官方七参数求解入口，加载本版本声明的 v2 检查点。
- `CHECKPOINTS.json`：本地 refinement 权重位置，统一评测时记录对应指纹。
- `DESIGN.md`：输入升级、来源、预算和验收边界。
- `runs/`：统一评测的本地坐标、日志与逐例记录，不覆盖历史记录。

本次只以短训练权重验证完整链路，不宣称质量超过 v027。替换训练权重后应新建对应评测版本，避免覆盖已留验收记录的检查点。

```powershell
& .\project\.venv\Scripts\python.exe -B -X utf8 project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v028_soft_observation_ppo/my_optimizer.py --case-ids 0 49 99 --threads 2 --require-feasible
```

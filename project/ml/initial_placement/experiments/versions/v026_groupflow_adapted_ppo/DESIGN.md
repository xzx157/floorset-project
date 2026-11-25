# GroupFlow + 新版尺寸奖励 PPO

复用 v025 的官方 solve 和 GroupFlow 交接，加载 v007 训练出的检查点。尺寸配置从检查点读取，采用训练时的近零温评价。第二阶段总限时 10 秒，策略保留每轮 8 步和 4 轮停滞退出。完整 solve 计时包含初值与后处理，检查点加载另计。[训练与配对验证](../../../../layout_refinement/experiments/versions/v007_annealed_reward_ppo/DESIGN.md)

从仓库根目录执行官方公开验证基本用例。

```powershell
& '.\project\.venv\Scripts\python.exe' -B -X utf8 project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v026_groupflow_adapted_ppo/my_optimizer.py --case-ids 0 49 99 --threads 2 --require-feasible
```

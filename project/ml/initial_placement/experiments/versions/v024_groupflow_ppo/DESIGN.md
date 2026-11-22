# v024 GroupFlow + ECBL PPO 公开验证对照

本实验测量 `v004_reference.npz` 对 GroupFlow 初始布局的改进。对照组直接输出 `v002_groupflow` 的结果，实验组对同一求解器生成的布局执行 v003 轮末评价搜索。本机缺少 v020 检查点，故本次使用仓库已有的传统求解器作为第一阶段。

实验组通过 [CHECKPOINTS.json](CHECKPOINTS.json) 加载在官方训练数据上训练的 `v004_reference.npz`。权重 SHA-256 为 `c518fd62ea8ee6ac7f49f2b4240dff648649b0842c3a8e4ca00483a321a91031`。使用检查点中的搜索配置和现有 `SearchBudget` 默认值。最多执行 64 步、8 轮和 400 次几何调用，每例搜索预算 10 秒，单次几何预算 1 秒，搜索种子为 0。保持搜索、选解和回退逻辑原样，采用输入代理目标选择轮末几何优化后的解。

统一评测器在求解后按官方公式打分，以 `RuntimeFactor=1` 计算本地成本并按规模加权。完整求解计时包含初始布局、交接和二阶段搜索。PPO 加载单独计时，记录于本地 `runs/` 中的 `run.log`。公开数据只用于验收。

## 复现

从仓库根目录顺序运行两组官方公开验证。两组均使用本机 CPU、2 个计算线程和评测种子 20261011。

```powershell
$evalPython = '.\project\.venv\Scripts\python.exe'
$evalBase = 'project/traditional/experiments/versions/v002_groupflow/my_optimizer.py'
$evalPpo = 'project/ml/initial_placement/experiments/versions/v024_groupflow_ppo/my_optimizer.py'
& $evalPython -B -X utf8 project/scripts/test_optimizer.py --optimizer $evalBase --all --threads 2 --seed 20261011 --require-feasible
& $evalPython -B -X utf8 project/scripts/test_optimizer.py --optimizer $evalPpo --all --threads 2 --seed 20261011 --require-feasible
```

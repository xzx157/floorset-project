# v010：补齐 PPO 的软约束观测

按 [观测协议 v2](../../../../../docs/RL_OBSERVATION_V2.md) 在状态中加入 Boundary、Grouping、MIB 违反计数的归一化值及完整 V_rel，并为候选动作加入四项变化。Critic 输入 13 维，Actor 每候选 36 维，隐藏宽度继续为 24，总参数 1,273。

`environment.py` 沿用 v003 的编辑、解码、掩码与候选采样，新增统计直接复用 v001 的 `evaluate_soft_constraints`。所有统计在原始几何上计算，无标签、无新增 LP，训练与推理共享实现。原始 MIB 尺寸固定时，其候选变化可能为零；优化后的违反情况仍只用于奖励和最佳输出，不冒充原始观测。

本版完成的是统计观测：Grouping 接触图的连通分量违反数、MIB 总冲突数、Boundary 总违反数及变化。完整 Grouping 接触图、逐组 MIB 明细、逐模块边界需求和墙约束路径尚未加入网络；这些结构信息不能由本版四个新增分量完全表达。

`policy.py` 复用 v003 的 Actor/Critic 前向和 PPOTrainer，单独维护 v2 的初始化、严格读写与按名称迁移。迁移将旧输入权重映射到同名特征，新行置零；迁移后的旧输出不变，随后才能学习新增特征。初始化采用新 Adam，不复用旧轨迹。

训练循环和尺寸评价来自 v007/v006，推理预算安排来自 v008。`search.py` 与 `inference.py` 在本版本保留对应循环，只替换环境/策略依赖及观测诊断，避免修改已归档代码或用全局 monkeypatch 注入环境。奖励、动作集、参考宽高、合法性检查和几何实现保持来源版本的定义，外部 SearchResult 仍为 v3。

## 文件

- `environment.py`：13/36 维特征、当前和候选的完整软约束统计。
- `policy.py`：v2 检查点、按特征名的 v1 迁移，复用原 PPOTrainer。
- `search.py`：逐步奖励的训练路径，读取本版环境及 v2 权重。
- `inference.py`：初始尺寸优先、轮末评价的推理路径。
- `train.py`：从旧策略迁移或从新策略继续训练，来源和观测诊断随权重记录。
- `checkpoints/`：本机新权重，不进入 Git；已有文件不覆盖。
- `runs/`：本地训练日志与诊断，完整数据不进入 Git。
- `VALIDATION.json`：验证完成后保存的摘要、配置和指纹。
- `RESULTS.md`：输入、梯度、短训练、完整求解验收结果及尚缺结构特征。

## 运行

从仓库根目录执行，选择新的输出名。训练只读取已审计的训练划分，默认单采样进程、两个原生计算线程。

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
& .\project\.venv\Scripts\python.exe -B -X utf8 -m project.ml.layout_refinement.experiments.versions.v010_soft_observation.train --internal-data project/ml/initial_placement/data/transformer --init-checkpoint project/ml/layout_refinement/checkpoints/v007_groupflow_annealed_20261123.npz --output project/ml/layout_refinement/experiments/versions/v010_soft_observation/checkpoints/policy.npz
```

首次集成检查采用较少更新，记录实际训练量。短训练和合法性检查只能证明输入、梯度、权重及完整推理链路可用，不能证明布局质量优于 v007。正式质量比较仍需固定内部验证集、相同几何预算和多个种子；公开验证不参与训练或检查点选择。

本机本次集成采用父权重 v007，运行 `--updates 2 --cases-per-update 2 --episodes 1 --workers 1`，输出 `checkpoints/soft_observation_smoke_20261123.npz`。正式训练命令的默认 16 次更新并未在本次执行。官方完整链路通过新建的 v028 入口测试，旧版本仍使用各自的观测和权重。

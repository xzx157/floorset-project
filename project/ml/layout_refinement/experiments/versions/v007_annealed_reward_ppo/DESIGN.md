# 使用新版尺寸奖励继续训练 PPO

从 `v005_groupflow_formal_20261123.npz` 载入 Actor 与 Critic，重新建立 Adam。GroupFlow 在官方 FloorSet-Lite 的已审计训练划分上生成初值。每个策略更新前固定权重采集轨迹。使用 v006 的近零温尺寸评价，初温与终温均为 `1e-9`，每次评价最多 512 个额外提案、16 次位置 LP。起点和每个拓扑动作后按新版优化结果计算奖励。下一动作继续读取参考宽高下的原始 ECBL 状态。[尺寸评价设计](../v006_annealed_sizing/DESIGN.md)

计划 16 次更新，每次 8 条轨迹，每条最多两轮，每轮 8 步。学习率 0.0005，训练种子 20261127。每条轨迹的时间预算等于评价次数上限乘以 2 秒，单次 LP 上限 1 秒。采用有限重抽并记录实际轨迹长度及失败原因。每 4 次更新原子发布一份策略权重，保存父权重、训练数据审计和尺寸配置指纹。

本机训练按需读取输入分片，主进程完成 GroupFlow 初值生成和 PPO 更新。最多两个工作进程对不同输入独立采样，同批策略更新等本批轨迹返回后执行。每个位置 LP 使用两个原生线程。本机时间限制造成的试探数差异会进入日志。

内部验证在同一批 GroupFlow 初值上比较旧策略、新策略与固定拓扑。三组采用同一近零温评价和 10 秒第二阶段上限。固定拓扑只评价初始拓扑，有机会提前完成。质量用官方公式和 `RuntimeFactor=1`，时间包含初值生成、交接与策略求解。

## 本机运行

从仓库根目录执行以下命令，输出到新的检查点。

```powershell
$ppoPython = '.\project\.venv\Scripts\python.exe'
$ppoData = 'project/ml/initial_placement/data/transformer'
$ppoWeights = 'project/ml/layout_refinement/checkpoints'
$ppoEntry = 'project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo'
$ppoOld = "$ppoWeights/v005_groupflow_formal_20261123.npz"
$ppoNew = "$ppoWeights/v007_groupflow_annealed_20261123.npz"
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
& $ppoPython -B -X utf8 -m "$ppoEntry.train" --internal-data $ppoData --init-checkpoint $ppoOld --output $ppoNew
& $ppoPython -B -X utf8 -m "$ppoEntry.validate" --internal-data $ppoData --old-checkpoint $ppoOld --checkpoint $ppoNew --output project/.tmp-v007-validation/results.json
```

阶段权重后缀为 `_u004`、`_u008` 和 `_u012`。可将阶段权重作为新一次训练的初始化。内部验证的 `cost` 越低越好，`solve_seconds` 含完整求解。官方运行入口见 [v026](https://github.com/xzx157/floorset-project/blob/b036e0d0e45362270e3d5bbb729bf3ed556ee33c/project/ml/initial_placement/experiments/versions/v026_groupflow_adapted_ppo/DESIGN.md)。

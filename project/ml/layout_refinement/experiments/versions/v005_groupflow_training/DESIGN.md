# ECBL PPO 正式训练与 GroupFlow 微调

正式预训练从本机的 `v004_reference.npz` 开始，用官方 FloorSet-Lite 训练分片上的扰动参考布局继续执行 32 次 PPO 更新。每次采集 8 条轨迹，每条最多 3 轮、每轮 8 步，学习率 0.001，种子 20261123。沿用 v004 的训练入口，输出到新的检查点。

本机缺少 v020 检查点。微调阶段使用 `v002_groupflow` 在相同训练划分上生成合法初值，与 v024 实验的首阶段一致。从正式预训练权重初始化，执行 16 次更新，每次 8 条轨迹，学习率 0.0005，种子 20261124。使用 v004 的采样与重抽逻辑和 v003 的 PPO 更新。训练奖励来自逐步的尺寸和位置优化，推理沿用轮末评价。每 4 次更新另存一份策略权重，初始化新训练时重建 Adam。

从审计后的内部验证集按种子 20261125 在 21、40、60、80、101、120 模块各抽 4 例。每例先用 GroupFlow 生成一份初值，再从该初值比较原 v004 权重、正式预训练权重和正式微调权重。在相同推理预算下记录最终代理代价、官方公式成本（`RuntimeFactor=1`）、硬约束合法性与阶段耗时。GroupFlow 接收题目输入和允许的固定几何。评测在求解结束后使用参考布局和参考指标打分。

## 文件

- `cases.py` 从经过审计的分片读取官方输入，并调用 GroupFlow 生成初值。
- `train.py` 执行 GroupFlow 初值微调、打印逐次更新及保存策略权重。
- `validate.py` 对同一批内部验证初值进行成对评测，生成逐例结果。

## 复现

在本机仓库根目录运行，输出文件名使用本次的新标签。

```powershell
$ppoPython = '.\project\.venv\Scripts\python.exe'
$ppoData = 'project/ml/initial_placement/data/transformer'
$ppoWeights = 'project/ml/layout_refinement/checkpoints'
$ppoPretrain = 'project.ml.layout_refinement.experiments.versions.v004_floorset_training.train'
$ppoVersion = 'project.ml.layout_refinement.experiments.versions.v005_groupflow_training'
$ppoRunTag = '20261123'
$ppoParent = "$ppoWeights/v004_reference.npz"
$ppoReference = "$ppoWeights/v005_reference_formal_$ppoRunTag.npz"
$ppoGroupFlow = "$ppoWeights/v005_groupflow_formal_$ppoRunTag.npz"
$ppoValidation = "project/ml/layout_refinement/experiments/benchmarks/ppo-formal-$ppoRunTag/internal_validation.json"
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'

& $ppoPython -B -X utf8 -m $ppoPretrain --internal-data $ppoData --initial-source reference --perturb-steps 4 --init-checkpoint $ppoParent --updates 32 --cases-per-update 8 --episodes 3 --seconds 60 --learning-rate 0.001 --seed 20261123 --output $ppoReference
& $ppoPython -B -X utf8 -m "$ppoVersion.train" --internal-data $ppoData --init-checkpoint $ppoReference --output $ppoGroupFlow
& $ppoPython -B -X utf8 -m "$ppoVersion.validate" --internal-data $ppoData --checkpoints $ppoParent $ppoReference $ppoGroupFlow --output $ppoValidation
```

评测记录中的 `weighted_cost` 是官方公式的本地加权值。`layout_changes` 记录相对 GroupFlow 初值被替换的数量，`cost_decreased` 和 `cost_increased` 记录替换对官方公式成本的实际影响。

# 预训练 PPO 从直接构造的 ECBL 起步

用训练分片上的参考布局扰动预训练得到的 `v005_reference_formal_20261123.npz` 选择拓扑动作。运行使用该权重的搜索配置。几何评价复用 v007 检查点记录的 v006 配置，每次至多 517 个尺寸试探和 16 次位置 LP。

初始软块取等面积正方形，固定块使用给定宽高，预放置块使用给定坐标和宽高。按垂直于排布方向的边长降序填入各排，分别从预放置块的上侧和右侧构造候选。将布局编码成 ECBL，用墙约束图解码并检查硬约束，选外框面积较小的合法结果。初值生成只用面积和允许的固定、预放置信息。两种分排都无法编码出合法 ECBL 时，实验报错。

沿用 v008 的不限时对照。PPO 每 8 步评价一次拓扑，走满 64 步。固定初始拓扑组使用相同的尺寸评价次数和种子。用相同的 24 个内部验证用例计算官方公式 Cost，固定 `RuntimeFactor=1`。对照衡量这份权重从分排初值开始的收益，另与 v008 的 GroupFlow 初值结果比较最终质量。

## 本机复现

在仓库根目录用 PowerShell 运行。终端逐例打印 Cost，最后一行汇总各组得分。

```powershell
$layoutPython = '.\project\.venv\Scripts\python.exe'
$layoutWeights = 'project/ml/layout_refinement/checkpoints'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
& $layoutPython -B -X utf8 -m project.ml.layout_refinement.experiments.versions.v009_pretrained_direct.validate --internal-data project/ml/initial_placement/data/transformer --checkpoint "$layoutWeights/v005_reference_formal_20261123.npz" --sizing-checkpoint "$layoutWeights/v007_groupflow_annealed_20261123.npz" --output project/ml/layout_refinement/experiments/benchmarks/pretrained-direct-recheck/internal_24.json
```

# v040 残余接触修复结果

v040 在 v039 后追加 v050。先沿实际边界和接触面寻找单块放置，受阻时尝试搬开一个邻块并联合重放。每次接受都检查完整布局的硬约束，并以实际线长、面积、软违反数计算独立于参考值的质量倍率上界。[设计](DESIGN.md) · [公开前冻结记录](SELECTION.json)

## 内部同初值对照

| 内部验证集 | v020 本地加权 Cost | v039 本地加权 Cost | v040 本地加权 Cost | 相对 v039 改善 | v040 合法 |
|---|---:|---:|---:|---:|---:|
| 36 题 | 1.268806575 | 1.255895102 | 1.249390471 | 0.518% | 36/36 |
| 24 题未见规模 | 1.198047723 | 1.198013509 | 1.190952620 | 0.589% | 24/24 |

相对 v039 为 4 胜、56 平，主要收益来自修复四处贴边违反。v050 在同一组起点单独运行平均耗时约 13 毫秒每题。面向 v020 重新训练的单轴 Q 在独立消融中弱于同预算固定顺序，最终入口采用确定性接触修复。[内部明细与复现](../../../../layout_refinement/experiments/versions/v050_residual_contacts/RESULTS.md) · [单轴 Q 消融](../../../../layout_refinement/experiments/versions/v049_axis_slack_q/RESULTS.md)

## 官方公开验证

方案和权重冻结后，0、49、99 号用例全部合法，保存坐标后重评分一致。CPU 两线程的全流程百题验收如下。每次独立调用 v020，完整 solve 合计包括整个布局流程，Cost 为本地 R=1。[三题摘要](runs/v040_v020_contacts__my_optimizer__cases_0-49-99__20261125_223620_241530_seed20261011/summary.json)

| 方法 | 加权 Cost ↓ | 完整 solve 合计秒 | 硬合法与重评分一致 | 贴边 / 分组 / MIB 违反 |
|---|---:|---:|---:|---:|
| v039 同机对照 | 1.034086964 | 99.815 | 100/100 | 24 / 15 / 0 |
| v040 首跑 | 1.035522068 | 250.587 | 100/100 | 21 / 20 / 0 |
| v040 冻结复测 | 1.034453087 | 114.785 | 100/100 | 24 / 13 / 0 |

两次 v040 的公开加权 Cost 比独立运行的 v039 分别高 0.139% 和 0.035%。从各次日志的 v020 输出线长、面积和软违反数重算，三个运行的初值加权 Cost 分别约为 1.034136、1.038374 和 1.034506，v020 几何阶段耗时分别为 71.773、143.344 和 75.110 秒。限时求解下的起点差异大于复测的最终分差。内部同初值对照给出了增量收益，官方公开百题的全流程测量未显示净收益。[v039 同机摘要](../v039_v020_operator_q/runs/v039_v020_operator_q__my_optimizer__cases_all100__20261125_224259_656745_seed20261011/summary.json) · [v040 首跑摘要](runs/v040_v020_contacts__my_optimizer__cases_all100__20261125_223715_882010_seed20261011/summary.json) · [v040 复测摘要](runs/v040_v020_contacts__my_optimizer__cases_all100__20261125_224643_241601_seed20261011/summary.json)

```powershell
$python = './project/.venv/Scripts/python.exe'
$v = 'project/ml/initial_placement/experiments/versions/v040_v020_contacts'
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
& $python -B -X utf8 project/scripts/test_optimizer.py --optimizer "$v/my_optimizer.py" --case-ids 0 49 99 --require-feasible
& $python -B -X utf8 project/scripts/test_optimizer.py --optimizer "$v/my_optimizer.py" --all --require-feasible
```

# v049 单轴联合精修消融

v020 的同一份合法初值直接评分，再分别交给 v039、两个固定顺序预算、一步模型和三次拟合的 Q。内部验证集按 12 个规模各选 3 题，种子 2026112506，CPU 两线程。分数采用官方本地 R=1，计时为额外精修时间。[配对摘要](runs/20261125_internal_36/summary.json)

| 方法 | 加权 Cost ↓ | 相对 v020 胜 / 平 / 负 | 精修合计秒 |
|---|---:|---:|---:|
| v020 | 1.265888583 | 0 / 36 / 0 | 0 |
| v039 | 1.253463047 | 8 / 28 / 0 | 4.765 |
| 固定顺序两次单轴 LP | 1.265869773 | 17 / 19 / 0 | 4.072 |
| 固定顺序四次单轴 LP | 1.265846729 | 20 / 16 / 0 | 6.597 |
| 一步预测四次单轴 LP | 1.265860783 | 18 / 18 / 0 | 6.733 |
| 多步 Q 四次单轴 LP | 1.265860793 | 19 / 17 / 0 | 6.649 |

每种方法均 36/36 硬合法。最好的单轴方案降低加权 Cost 0.0033%，三个四动作方案都保持了 27 个贴边、7 个分组和 137 个 MIB 违反。v039 将贴边违反减到 25，主要收益来自一题 120 模块布局。它在 v020 之后仍有 17 个贴边违反，v039 修掉其中两个，单题 Cost 从 1.989067 降到 1.898030。单轴保序 LP 对这一题未取得可用改进。

训练在独立内部训练分片，冻结 v020 生成 60 个起点，共采集 628 条反事实动作转移。按真实 R=1 训练目标计算，只观察到 96 条正回报，22 条贴边或分组动作转移均未产生正回报。采用当前六个动作和四次预算时，多步估值没有超过固定顺序。下一版将算力转向可以越过阻塞的接触修复。[训练摘要](runs/20261125_training/summary.json) · [v050 设计](../v050_residual_contacts/DESIGN.md)

```powershell
$python = './project/.venv/Scripts/python.exe'
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
$v = 'project/ml/layout_refinement/experiments/versions/v049_axis_slack_q'
$run = Get-Date -Format 'yyyyMMdd_HHmmss'
& $python -B -X utf8 -m project.ml.layout_refinement.experiments.versions.v049_axis_slack_q.train --output "$v/checkpoints/$run"
& $python -B -X utf8 -m project.ml.layout_refinement.experiments.versions.v049_axis_slack_q.audit --models "$v/checkpoints/$run" --output "$v/runs/$run/summary.json"
```

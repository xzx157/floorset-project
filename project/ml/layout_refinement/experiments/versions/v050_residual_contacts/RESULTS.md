# v050 接触修复内部配对

每题计算一次 v020，再对照 v039、v050 和 v039 后接 v050。内部验证的第一组是 12 个训练规模各三题，第二组是 12 个训练未用规模各两题。所有方法使用同样的一组合法初始矩形。Cost 是官方本地 R=1 的规模加权均值，计时合计只含第二阶段。[36 题摘要](runs/20261125_internal_36/summary.json) · [24 题摘要](runs/20261125_unseen_24/summary.json)

| 方法 | 36 题 Cost ↓ | 36 题精修秒 | 24 题 Cost ↓ | 24 题精修秒 |
|---|---:|---:|---:|---:|
| v020 | 1.268806575 | 0 | 1.198047723 | 0 |
| v039 | 1.255895102 | 10.750 | 1.198013509 | 7.894 |
| v020 + v050 | 1.255665049 | 0.449 | 1.190986834 | 0.330 |
| v039 + v050 | **1.249390471** | 11.029 | **1.190952620** | 8.306 |

所有方法均 60/60 硬合法。v039 后接 v050 后，36 题 Cost 降低 0.518%，3 胜 33 平，贴边违反 25 → 22。24 题 Cost 降低 0.589%，1 胜 23 平，贴边违反 6 → 5。两组单独运行 v050 平均增加约 13 毫秒每题。120 和 119 模块的个别修复贡献了多数加权收益，收益分布集中。

单块重插入原型在 48 道内部训练题上没有降低软违反。验证时，单块候选修复了 90、119 和 120 模块的三个布局，70 模块布局通过双块联合重放修复。两组都支持组合入口 v040，公开验收前冻结为三轮、768 次候选评分以及 0.16 秒接触搜索预算。[v040 冻结记录](../../../../initial_placement/experiments/versions/v040_v020_contacts/SELECTION.json)

```powershell
$python = './project/.venv/Scripts/python.exe'
$v = 'project/ml/layout_refinement/experiments/versions/v050_residual_contacts'
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
$run = Get-Date -Format 'yyyyMMdd_HHmmss'
& $python -B -X utf8 -m project.ml.layout_refinement.experiments.versions.v050_residual_contacts.audit --output "$v/runs/internal36_$run/summary.json"
& $python -B -X utf8 -m project.ml.layout_refinement.experiments.versions.v050_residual_contacts.audit --scales 24 34 45 55 65 75 85 95 105 111 116 119 --per-scale 2 --seed 2026112507 --output "$v/runs/unseen24_$run/summary.json"
```

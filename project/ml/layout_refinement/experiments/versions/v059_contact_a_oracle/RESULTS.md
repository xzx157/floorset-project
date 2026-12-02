# v059 接触动作的终局收益

完成 24 题预跑，再对 24 个规模采集 288 道内部训练题和独立 96 道内部验证题。每题只生成一次 Transformer 合法化布局，执行完整 A 测同题预算。候选菜单和逐轮几何用时均计入各自路径。正式两组共实际调用 A 959 次，全部终局通过硬合法性。本轮回放和选模均使用受审计内部数据。[预跑](runs/20261126_pilot_24/summary.json) · [训练池](runs/20261126_train_288/summary.json) · [内部验证集](runs/20261126_validation_96/summary.json)

| 方法 | 288 题加权 Cost ↓ | 96 题加权 Cost ↓ | 96 题后续实耗秒数 |
| --- | --- | --- | --- |
| 直接完整 A | 1.248200766 | 1.216148683 | 45.529 |
| 生成菜单后优化原布局 | 1.248838177 | 1.216709167 | 44.542 |
| 一步启发式 | 1.248141386 | 1.216283479 | 44.587 |
| 两步启发式 | 1.248009624 | 1.216036219 | 44.578 |
| 一步事后最优 | 1.246823180 | 1.215627442 | 44.568 |
| 两步事后最优 | 1.246483380 | 1.215296143 | 44.580 |

训练题上，一步事后择优比同菜单贪心低 0.1056%，两步比一步事后择优再低 0.0273%。验证题上对应增益为 0.0539% 和 0.0273%，分别只有 2 题产生净收益，规模分层配对 bootstrap 的 95% 改善区间下界均为零。原生求解和几何验收仍会有墙钟越界，验证集路线的单题最大越界为 4.9 毫秒，训练集的最大值为 37.3 毫秒，均计入实耗。

| 规模 | 有首轮候选 | 有贴边候选 | 有分组候选 | 两类都可选 | 有不同的第二步终局 |
| --- | --- | --- | --- | --- | --- |
| 288 道训练题 | 47 | 38 | 16 | 7 | 36 |
| 96 道内部验证题 | 10 | 8 | 4 | 2 | 7 |

验证集中 17 题有分组目标，实际生成合格分组候选的有 4 题。其中 3 题的 A 后 Cost 低于生成菜单后保留原布局。贴边对应 9 个有目标的题、8 个有候选的题、4 个改善的题。候选生成和真实终局收益都限制了可用监督。

若允许在开局事后选择直接完整 A 或实际发生几何变化的动作，一步和两步在验证集的加权改进上限分别为 0.0807% 和 0.1081%。第二步只让一例此前无收益的题变为有收益。根据训练回放中一步贡献的大部分收益，先拟合 v060 一步排序。[按动作与预算拆解](runs/20261126_analysis/summary.json) · [数据量和容量对照](../v060_contact_a_ranker/RESULTS.md)

## 复现

```powershell
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
$python = './project/.venv/Scripts/python.exe'
$base = 'project/ml/layout_refinement/experiments/versions/v059_contact_a_oracle'
$module = 'project.ml.layout_refinement.experiments.versions.v059_contact_a_oracle'
$run = Get-Date -Format 'yyyyMMdd_HHmmss'
& $python -B -X utf8 -m "$module.collect" --split training --per-scale 12 --seed 2026112642 --replay "$base/checkpoints/train_$run" --output "$base/runs/train_$run/summary.json"
& $python -B -X utf8 -m "$module.collect" --split validation --per-scale 4 --seed 2026112643 --replay "$base/checkpoints/val_$run" --output "$base/runs/val_$run/summary.json"
& $python -B -X utf8 -m "$module.analyze" --train "$base/checkpoints/train_$run" --validation "$base/checkpoints/val_$run" --output "$base/runs/analysis_$run/summary.json"
```

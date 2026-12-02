# v056 终局回报拓扑 Q

用 24 个规模各四道内部训练题，在同一个 Transformer 合法化布局上展开 raw 和浅层的各条四步路径。72 题用于拟合，24 题单独校准。103 个拟合动作对中，浅层的终局优势为 6 个正、94 个相同、3 个负。全部 96 题上，沿 raw 走到底的加权 Cost 为 1.204811607。事后用真实 A 后 Cost 从每题的全部终局中择优，为 1.204781531，只有 4 题比 raw 好，降幅上限为 0.0025%。这个上限限于采样题、现有动作、展开预算和终局入围规则。[训练摘要](runs/20261126_training/summary.json)

24 道校准题上，raw 和事后择优同为 1.177357118。允许预测正收益时切到浅层会使 Cost 升到 1.177684309。选择的校准门槛采用全程 raw。权重仍保存，用于测量解除门槛后的效果。

## 同起点内部验证

另取 48 道内部验证题，与 v055 的两组 48 题无重叠。每题共享一份 Transformer 合法化布局和重复候选的实际 A 输出。所有方法 48/48 硬合法，拓扑预算最多四次展开和三个候选 A 名额。[逐题配对](runs/20261126_holdout_48/summary.json)

| 方法 | 本地加权 Cost ↓ | 相对 raw 胜 / 平 / 负 | A 调用 |
| --- | --- | --- | --- |
| 直接快速 A | 1.153975769 | 0 / 31 / 17 | 48 |
| raw + A | 1.152849191 | 0 / 48 / 0 | 177 |
| 自适应前沿 + A | 1.152850836 | 0 / 47 / 1 | 177 |
| v055 多步 Q + A | 1.153385847 | 0 / 46 / 2 | 177 |
| v056 Q 无门槛 + A | 1.152849191 | 0 / 48 / 0 | 177 |
| v056 Q 经校准 + A | 1.152849191 | 0 / 48 / 0 | 177 |

解除门槛的 v056 在 27 题展开过浅层父节点，改变了 10 题的入围候选，终局 Cost 全部与 raw 相同。v055 在 50 和 120 模块两题退化。新目标消除了这批题中观察到的退化，尚无超越 raw 的收益。冻结校准版按全程 raw 运行。[完整流程入口](../../../../initial_placement/experiments/versions/v043_topology_rollout_q/DESIGN.md)

## 复现

```powershell
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
$python = './project/.venv/Scripts/python.exe'
$base = 'project/ml/layout_refinement/experiments/versions/v056_topology_rollout_q'
$module = 'project.ml.layout_refinement.experiments.versions.v056_topology_rollout_q'
$run = Get-Date -Format 'yyyyMMdd_HHmmss'
& $python -B -X utf8 -m "$module.train" --output "$base/checkpoints/$run"
& $python -B -X utf8 -m "$module.audit" --models "$base/checkpoints/$run" --output "$base/runs/holdout48_$run/summary.json"
```

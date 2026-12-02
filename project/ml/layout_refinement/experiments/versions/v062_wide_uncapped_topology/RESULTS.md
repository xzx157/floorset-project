# v062 大规模题扩大几何入围

复测 v061 中 110、115、120 模块各四道内部验证题。12 道合法化布局的指纹均与 v061 一致。每题的直接 A、前五、前十六共用同一份合法化输入和实际 A 缓存。拓扑与几何无墙钟截止，全部精修结果硬合法。一题因 ECBL 锚点冲突走直接 A。[逐题与候选分数](runs/20261126_large_12/summary.json)

| 方法 | R=1 加权 Cost ↓ | 相对直接 A | 胜 / 平 / 负 | 完整 solve 秒数 |
| --- | --- | --- | --- | --- |
| 直接完整 A | 1.137906726 | — | — | 23.501 |
| 1024 快评，完整 A 后按输入代理择优前五 | 1.137906726 | 0% | 0 / 12 / 0 | 113.284 |
| 前五事后真值最优 | 1.137869853 | −0.0032% | 2 / 10 / 0 | 113.284 |
| 1024 快评，完整 A 后按输入代理择优前十六 | 1.137633183 | −0.0240% | 2 / 10 / 0 | 251.367 |
| 前十六事后真值最优 | 1.137584159 | −0.0283% | 3 / 9 / 0 | 251.367 |

扩大入围发现了两题在前五之外有更好的终局。其事后最优分别位于 raw 第 9、7 名。按输入代理部署式选择的最大实际改善出现在一题 110 模块布局，Cost 从 1.073227 降到 1.068600。宽入围的整体收益约为 0.024%，完整 solve 约为直接 A 的 10.7 倍。本次 12 题专查大规模入围覆盖，完整 48 题的估计见 v061。[全规模对照](../v061_uncapped_topology/RESULTS.md)

## 复现

```powershell
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
$python = './project/.venv/Scripts/python.exe'
$root = 'project/ml/layout_refinement/experiments/versions'
$module = 'project.ml.layout_refinement.experiments.versions.v062_wide_uncapped_topology'
$run = Get-Date -Format 'yyyyMMdd_HHmmss'
& $python -B -X utf8 -m "$module.audit" --primary "$root/v061_uncapped_topology/runs/20261126_internal_48/summary.json" --output "$root/v062_wide_uncapped_topology/runs/large12_$run/summary.json"
```

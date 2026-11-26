# v048 含时间项的公开百题对照

冻结算法后，在同一台 CPU 上用两线程和种子 20261011 顺序运行 v045 与 v048。两个入口分别从头推理、合法化和精修。含时 Cost 使用每题实测 solve 时间和官方公布的 Alpha 历史逐题中位数，通过官方公式算出每题 Cost 后按模块数加权。隐藏榜使用赛事评测的逐题时间中位数。[冻结记录](SELECTION.json) · [Alpha 时间口径](../../../../../docs/official/README.md)

| 版本 | 含时加权 Cost ↓ | 本地 R=1 Cost ↓ | 完整 solve 秒数 | 硬合法 | 时间倍率触底 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v045，本轮复跑 | 0.730815436 | 1.035813861 | 122.943 | 100/100 | 76/100 |
| v048 | **0.720274298** | **1.028622421** | **94.008** | 100/100 | **91/100** |

v048 的含时 Cost 降低 **1.442%**，逐题 **84 胜 / 4 平 / 12 负**，完整 solve 时间降低 **23.54%**。两版保存坐标后均通过官方重评分。历史快照 v045 的完整 solve 时间为 91.837 秒，对应含时 Cost 0.724374。新版实测 Cost 比该快照低约 0.57%。[v045 本轮 Alpha 重算](../v045_measured_geometry_budget/runs/v045_measured_geometry_budget__my_optimizer__cases_all100__20261127_002136_677596_seed20261011/alpha_summary.json) · [v045 历史快照](../v045_measured_geometry_budget/RESULTS.md) · [v048 Alpha 重算](runs/v048_exact_geometry__my_optimizer__cases_all100__20261127_002431_446408_seed20261011/alpha_summary.json) · [v048 逐题记录](runs/v048_exact_geometry__my_optimizer__cases_all100__20261127_002431_446408_seed20261011/summary.json)

几何精修实测从 50.938 秒降到 37.659 秒，合法化阶段从 71.934 秒到 56.292 秒，入口初始化分别为 0.708 和 0.629 秒。两个版本复用同一合法化器，独立运行的合法化时间存在波动。保留 v048 的布局和精修时间，把其合法化时间逐题换成同期 v045 实测值，情景分为 **0.723465**。这一重算衡量合法化时间差对结果的影响。

新版精确步骤尝试 196 次，接受 162 次，末端滑动改变 97 题的坐标，终局硬检查回退 0 次。按题规模加权的面积正超额由 **1.031% 降至 0.363%**，线长正超额由 1.496% 降至 1.384%。贴边与分组的未加权违反数从 24 / 17 变为 21 / 20，MIB 违反均为零。[v048 官方诊断](runs/v048_exact_geometry__my_optimizer__cases_all100__20261127_002431_446408_seed20261011/diagnostics.json)

## 内部同起点对照

在 12 个规模各 4 题的内部验证集上复核预算。两版共享每题的实际合法化输出，转入几何前的用时按同一项计入。新版加权布局 Cost 从 **1.150590 降到 1.146714**，29 胜 / 14 平 / 5 负。其几何用时从 24.529 秒降至 18.507 秒，完整 solve 从 52.599 秒降至 46.577 秒。所有终局硬合法。18 项接口及几何回归测试通过。[内部逐题对照](runs/20261127_internal48_warm/summary.json)

## 复现

```powershell
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$python = './project/.venv/Scripts/python.exe'
$versions = 'project/ml/initial_placement/experiments/versions'
$module = 'project.ml.initial_placement.experiments.versions.v048_exact_geometry'
$run = Get-Date -Format 'yyyyMMdd_HHmmss'
& $python -B -X utf8 -m "$module.audit" --output "$versions/v048_exact_geometry/runs/internal48_$run/summary.json"
$note = "timed comparison $run"
foreach ($name in @('v045_measured_geometry_budget', 'v048_exact_geometry')) {
    & $python -B -X utf8 project/scripts/test_optimizer.py --optimizer "$versions/$name/my_optimizer.py" --all --threads 2 --seed 20261011 --require-feasible --note $note
    if ($LASTEXITCODE -ne 0) { throw "Official evaluation failed for $name" }
    $record = Get-ChildItem "$versions/$name/runs" -Directory -Filter '*__cases_all100__*' | Where-Object {
        (Get-Content -Encoding UTF8 -Raw (Join-Path $_.FullName 'config.json') | ConvertFrom-Json).note -eq $note
    }
    & $python -B -X utf8 project/scripts/score_report.py --summary (Join-Path $record.FullName 'summary.json') --output "project/.tmp-alpha-$name-$run"
    if ($LASTEXITCODE -ne 0) { throw "Alpha recomputation failed for $name" }
}
```

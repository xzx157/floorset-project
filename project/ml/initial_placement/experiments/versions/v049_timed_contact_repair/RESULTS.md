# v049 含时几何精修

## 公开百题再次复测

以同一 CPU、两线程和种子 20261011 分别运行两个冻结版本，再用同一份逐题合法化输出复测几何阶段。含时 Cost 用官方 Alpha 历史逐题中位数重算，所有布局通过官方硬约束检查。

| 测法 | 版本 | 含时加权 Cost ↓ | 布局 Cost（R=1）↓ | solve 秒数 | 硬合法 |
| --- | --- | ---: | ---: | ---: | ---: |
| 独立运行 | v048 | 0.720074 | 1.028677 | 75.735 | 100/100 |
| 独立运行 | v049 | **0.717743** | **1.025347** | **66.846** | 100/100 |
| 同起点配对 | v048 | 0.720030 | 1.028615 | 75.904 | 100/100 |
| 同起点配对 | v049 | **0.717723** | **1.025318** | **66.956** | 100/100 |

独立运行中，v049 的含时 Cost 降低 0.32%，solve 时间减少 11.74%。两次独立运行的 Transformer 和合法化分别用时 41.246 秒和 41.099 秒。同起点配对的共用前置耗时为 41.259 秒，几何用时从 34.645 秒降到 25.698 秒，降幅 25.83%。

两种测法中，两个版本的 100 题时间倍率均为 0.7，本轮含时分差来自布局质量。独立运行的分组违反总数为 19 和 16，贴边违反均为 21，MIB 违反均为零。[v048 独立复测](../v048_exact_geometry/runs/v048_exact_geometry__my_optimizer__cases_all100__20261202_014106_589909_seed20261011/alpha_summary.json) · [v049 独立复测](runs/v049_timed_contact_repair__my_optimizer__cases_all100__20261202_014259_588131_seed20261011/alpha_summary.json) · [同起点配对复测](runs/20261202_014106_202_public_paired_retest/summary.json)

## 公开百题同起点计时复核

每题只运行一次 Transformer 和合法化，再按规模奇偶轮换两版几何器的先后顺序。逐版求解时间为同一题实测的前置时间，加各自几何和输出转换的时间。两版坐标都通过原评分器的硬约束检查。下表按官方 Alpha 历史逐题中位数重算，前置实耗合计 163.417 秒。[配对逐题结果](runs/20261202_public_paired/summary.json)

| 版本 | 含时加权 Cost ↓ | 布局 Cost（R=1）↓ | 几何秒数 | 配对 solve 秒数 | 时间倍率触底 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v048 | 0.825432 | 1.031063 | 61.716 | 225.133 | 4/100 |
| v049 | **0.808525** | 1.034951 | **43.126** | **206.543** | **15/100** |

含时 Cost 降低 **2.05%**，逐题 91 胜、9 负。几何时间减少 **30.12%**，完整时间减少 **8.26%**。布局 Cost 上升 **0.38%**，显示更短的精修预算会使部分题的几何质量回退。若把同一批布局的时间倍率全部置为 0.7，两版对应 0.721744 和 0.724466，差异由布局质量决定。

## 公开百题独立实测

源码与预算冻结后，用同一台 CPU、两线程和种子 20261011 运行官方公开验证集。按每题实际求解时间及官方 Alpha 历史逐题中位数重算含时 Cost。[冻结记录](SELECTION.json) · [计分口径](../../../../../docs/official/README.md)

| 版本 | 含时加权 Cost ↓ | 布局 Cost（R=1）↓ | 完整 solve 秒数 | 硬合法 |
| --- | ---: | ---: | ---: | ---: |
| v048 本轮独立复跑 | 0.843773 | 1.031738 | 235.823 | 100/100 |
| v049 本轮独立运行 | 0.757437 | 1.031356 | 109.520 | 100/100 |
| v048 历史归档 | 0.720274 | 1.028622 | 94.008 | 100/100 |

共有合法化器在本轮独立运行中分别耗时 171.125 秒和 79.359 秒。两版分别初始化 1.545 秒和 0.456 秒。v049 的末端修复在 2 题各消除 1 个软违反，合计花费 0.106 秒，所有输出通过官方坐标重评分。[v048 本轮含时分](../v048_exact_geometry/runs/v048_exact_geometry__my_optimizer__cases_all100__20261202_011539_441339_seed20261011/alpha_summary.json) · [v049 本轮含时分](runs/v049_timed_contact_repair__my_optimizer__cases_all100__20261202_012152_347012_seed20261011/alpha_summary.json) · [v049 逐题结果](runs/v049_timed_contact_repair__my_optimizer__cases_all100__20261202_012152_347012_seed20261011/summary.json) · [v048 历史归档](../v048_exact_geometry/RESULTS.md)

## 内部验证集

36 题覆盖 12 个规模。每题共用冻结 Transformer 的实际合法化输出，前置耗时逐题统一，几何步骤交替计时。所有方法输出均硬合法。[逐题摘要](runs/20261202_internal36/summary.json)

| 调度 | 加权布局 Cost（R=1）↓ | 几何秒数 | 完整 solve 秒数 | 含时情景 Cost ↓ |
| --- | ---: | ---: | ---: | ---: |
| v048 | 1.149642 | 24.409 | 89.051 | 0.933799 |
| v049 采用的调度 | 1.149020 | 15.687 | 80.328 | 0.893057 |
| 增加几何前提前退出条件 | 1.148996 | 15.877 | 80.518 | 0.894203 |

情景分假定每题 v048 时间为参考中位数的 50%，再逐题使用两版实际的完整耗时比。新版几何耗时降低 35.73%，完整耗时降低 9.80%。布局分为 5 胜、10 平、21 负，加权下降 0.054%。末端差约束修复在较早的 36 题预跑中修复 1 次贴边违反。最终 36 题的末端搜索额外用时 0.168 秒，接收次数为 0。21 项位置、几何和接触修复测试通过。

24 题中，按连续优化的阶段中途投影使完整耗时从 68.191 秒增至 85.127 秒。同批题的独立几何消融中，直接用精确锥规划代替 QP 和旧形状搜索把布局 Cost 从 1.184723 升到 1.257323。最终调度保留位置步骤，用整段时限减少重复求解。

## 复现

```powershell
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$python = './project/.venv/Scripts/python.exe'
$versions = 'project/ml/initial_placement/experiments/versions'
$module = 'project.ml.initial_placement.experiments.versions.v049_timed_contact_repair'
$run = Get-Date -Format 'yyyyMMdd_HHmmss'
& $python -B -X utf8 -m "$module.audit" --output "$versions/v049_timed_contact_repair/runs/internal36_$run/summary.json"
if ($LASTEXITCODE -ne 0) { throw "Internal comparison failed" }
$note = "timed geometry comparison $run"
foreach ($name in @('v048_exact_geometry', 'v049_timed_contact_repair')) {
    & $python -B -X utf8 project/scripts/test_optimizer.py --optimizer "$versions/$name/my_optimizer.py" --all --threads 2 --seed 20261011 --require-feasible --note $note
    if ($LASTEXITCODE -ne 0) { throw "Official evaluation failed for $name" }
    $record = Get-ChildItem "$versions/$name/runs" -Directory -Filter '*__cases_all100__*' | Where-Object {
        (Get-Content -Encoding UTF8 -Raw (Join-Path $_.FullName 'config.json') | ConvertFrom-Json).note -eq $note
    }
    & $python -B -X utf8 project/scripts/score_report.py --summary (Join-Path $record.FullName 'summary.json') --output "project/.tmp-alpha-$name-$run"
    if ($LASTEXITCODE -ne 0) { throw "Alpha recomputation failed for $name" }
}
```

使用同一份合法化输出复核含时 Cost 时，将计时探针的三个入口文件临时放在版本目录下。原始坐标和完整日志留在本地临时目录。

```powershell
$source = "$versions/v049_timed_contact_repair/timing_probe"
$probe = "$versions/timed_pair_$run"
$work = "project/.tmp-timed-pair-$run"
New-Item -ItemType Directory -Path $probe, $work | Out-Null
foreach ($name in @('my_optimizer.py', 'DESIGN.md', 'CHECKPOINTS.json')) {
    Copy-Item -LiteralPath (Join-Path $source $name) -Destination $probe
}
$env:FLOORSET_TIMING_TRACE = [IO.Path]::GetFullPath("$work/geometry.jsonl")
& $python -B -X utf8 project/scripts/test_optimizer.py --optimizer "$probe/my_optimizer.py" --all --no-snapshot --export-dir "$work/official" --threads 2 --seed 20261011 --require-feasible
if ($LASTEXITCODE -ne 0) { throw "Paired timing failed" }
& $python -B -X utf8 "$source/report.py" --trace "$work/geometry.jsonl" --official "$work/official" --output "$work/summary.json"
```

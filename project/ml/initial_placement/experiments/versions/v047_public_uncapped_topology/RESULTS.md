# v047 无时限拓扑策略官方百题

在同一台 CPU 上用两线程顺序运行官方公开验证集 100 题。各方法共用每题的 Transformer 合法化起点和 v046 无时限 A。直接 A 的 100 个布局与单独运行的 v046 逐坐标一致。14 题遇到 ECBL 编码冲突，拓扑路线都走同题直接 A。全批实际精修 1,692 个不同输入布局，各方法均 100/100 硬合法。统一入口保存坐标的重评分一致。[冻结配置](SELECTION.json) · [入口官方报告](runs/v047_public_uncapped_topology__my_optimizer__cases_all100__20261126_094233_671169_seed20261011/summary.json) · [逐题策略及候选明细](runs/v047_public_uncapped_topology__my_optimizer__cases_all100__20261126_094233_671169_seed20261011/portfolio.json)

| 方法 | 百题 R=1 加权 Cost ↓ | 相对直接 A | 胜 / 平 / 负 | A 次数 | 100 题原始秒数 | 93 题秒数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 直接 A | 1.027628816 | — | — | 100 | 495.655 | 225.268 |
| 只编解码 + A | 1.027506663 | −0.0119% | 47 / 22 / 31 | 100 | 252.421 | 227.541 |
| 112 快评 raw 第一名 | 1.027322636 | −0.0298% | 49 / 22 / 29 | 100 | 336.356 | 264.811 |
| 112 快评第一名 + 原布局保护选择 | 1.026438197 | −0.1159% | 31 / 69 / 0 | 186 | 700.242 | 370.628 |
| 1024 快评 raw 第一名 | 1.027199489 | −0.0418% | 48 / 22 / 30 | 100 | 665.599 | 601.092 |
| 1024 快评第一名 + 原布局保护选择 | 1.026275351 | −0.1317% | 26 / 74 / 0 | 186 | 1,029.475 | 706.900 |
| 1024 快评前五 + 原布局保护选择 | 1.025857028 | −0.1724% | 44 / 56 / 0 | 530 | 1,502.366 | 1,132.520 |
| 1024 快评前十六 + 原布局保护选择 | **1.025368898** | **−0.2199%** | **58 / 42 / 0** | 1,476 | 2,892.768 | 2,302.947 |
| 四步 raw，至多三候选 | 1.025956223 | −0.1628% | 37 / 63 / 0 | 358 | 880.371 | 573.355 |
| v055 多步 Q，至多三候选 | 1.026422371 | −0.1174% | 38 / 62 / 0 | 358 | 881.140 | 574.211 |
| v056 校准多步 Q，至多三候选 | 1.025956223 | −0.1628% | 37 / 63 / 0 | 358 | 880.525 | 573.323 |
| 1024 快评前五池事后最优 | 1.025679579 | −0.1897% | 61 / 39 / 0 | 530 | 1,502.366 | 1,132.520 |
| 1024 快评前十六池事后最优 | 1.025209060 | −0.2355% | 71 / 29 / 0 | 1,476 | 2,892.768 | 2,302.947 |

胜平负以同题直接 A 为基线，Cost 绝对差不超过 1e-9 计为持平。直接采用 raw 第一名在两档分别回退 29 和 30 题。保留原布局并用完整 A 后的物理质量和输入代理选择，前十六改善 58 题。103 模块的第 82 题从 1.083239 降到 1.058007，96 模块的第 75 题从 1.183575 降到 1.140930。前五与前十六池的事后真值最优均包含原布局 A。

四步 raw 和两版 Q 共用同一四步搜索与三候选设置。v055 改变了 70 题的扩展路径、34 题的入围，和该组 raw 相比 4 胜、91 平、5 负，加权 Cost 高 **0.0454%**。v056 的路径、入围、Cost 与匹配 raw 逐题一致。四步 raw 在 93 题上使用直接 A 的 **2.55 倍**时间，前五和前十六分别使用 **5.03 倍**和 **10.22 倍**。

总分与胜平负使用全部 100 题。阶段实耗加总包含共同推理与合法化、各方法的拓扑、必要的各次 A 和保护选择。统一入口一次计算整组策略，官方记录的总 solve 实耗为 3,414.461 秒，初始化另用 1.591 秒。Windows 待机区间与 55–60、74 号题相交，原始耗时全部保留，另对其余 93 题报告耗时。原始与 93 题计时来自同次运行。[计时及候选记录](runs/v047_public_uncapped_topology__my_optimizer__cases_all100__20261126_094233_671169_seed20261011/portfolio.json)

## 复现

```powershell
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$python = './project/.venv/Scripts/python.exe'
$version = 'project/ml/initial_placement/experiments/versions/v047_public_uncapped_topology'
$tag = 'paired_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$trace = Join-Path (Get-Location) "$version/runs/$tag/portfolio_solutions.jsonl"
$env:FLOORSET_UNCAPPED_TOPOLOGY_TRACE = $trace
$note = "Uncapped paired topology and Q strategies; trace $tag"
& $python -B -X utf8 project/scripts/test_optimizer.py --optimizer "$version/my_optimizer.py" --all --threads 2 --seed 20261011 --require-feasible --note $note
if ($LASTEXITCODE -ne 0) { throw 'Official solve failed' }
$run = Get-ChildItem "$version/runs" -Directory -Filter '*__cases_all100__*' | Where-Object {
    (Get-Content -Encoding UTF8 -Raw (Join-Path $_.FullName 'config.json') | ConvertFrom-Json).note -eq $note
}
& $python -B -X utf8 -m project.ml.initial_placement.experiments.versions.v047_public_uncapped_topology.report --run $run.FullName --trace $trace
```

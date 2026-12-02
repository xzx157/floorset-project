# v051 贴边残余触发的精确 HPWL 精修

## 官方公开验证集

冻结触发条件和预算后，用统一入口测 100 题。每题在同一 v050 终局记录两路结果，各自计入完成输出的耗时。首轮发现正式入口传递的是矩形列表，8 道触发题在求参考值前失败。统一使用 NumPy 表示后对这 8 题补跑，另外 92 题在进入该分支前返回，沿用原配对记录。重评分核对了 100 份实际输出，贴边、分组连通和 MIB 违反数逐题逐项持平。

| 版本 | 加权布局 Cost（R=1）↓ | 加权含时 Cost ↓ | 完整求解秒数 | 硬合法 |
| --- | ---: | ---: | ---: | ---: |
| v050 | 1.033468351 | **0.797743550** | 194.045 | 100/100 |
| v051 | 1.033468351 | 0.797758330 | 194.268 | 100/100 |

含时 Cost 按官方 Alpha 历史逐题中位数重算。8 道题执行追加精修，候选均回退。额外锥规划及判断共约 0.219 秒，完整求解增加 0.222 秒，含时 Cost 上升约 0.0019%。当前含时优先版本仍为 v050。正式 v051 入口在基本样例 0、49、99 上全部通过，21 项相关单元测试通过。[公开配对明细](runs/20261202_public_paired/summary.json) · [正式入口基本验收](runs/v051_residual_cone__my_optimizer__cases_0-49-99__20261202_130521_408042_seed20261011/summary.json)

## 内部验证

同一 v050 终局的 36 题中，直接搬移、单阻挡挪动、单轴联动和固定尺寸二维搬移均回退。另取 12 题对照追加位置 QP、标准锥规划、交替分离锥规划、尺寸搜索、轴向滑动和完整再精修。单次标准锥规划使 5 题的布局 Cost 下降，加权布局 Cost 从 1.148814 降至 1.148517，耗时从 30.171 秒增至 31.481 秒。完整再精修的布局 Cost 为 1.148246，耗时 35.491 秒。[拓扑消融](runs/20261202_topology_ablation/summary.json) · [几何消融](runs/20261202_development12/summary.json)

从已有内部起点选出曾出现贴边或分组连通违反的 9 题。按同题的实际耗时比较三种预算，标准预算与宽预算均修正两项贴边违反。标准预算少用约 0.186 秒。再按 v050 的实际残余计数重放触发条件，保留 4 题的标准预算和原有两个修正。重放略去触发检查本身的开销。对照中的 40、101 模块题布局 Cost 分别从 1.555175 降至 1.465221、从 1.292700 降至 1.236473。[残余样例](runs/20261202_residual9/summary.json) · [触发重放](runs/20261202_residual9/gate_replay.json)

| 9 道内部题 | 加权布局 Cost（R=1）↓ | 求解秒数 | 基线时间占中位数 20% 情景 ↓ | 基线时间占中位数 50% 情景 ↓ |
| --- | ---: | ---: | ---: | ---: |
| v050 | 1.209815 | 32.477 | 0.846871 | 0.982675 |
| 任何贴边或分组违反均触发 | 1.204507 | 33.534 | 0.843155 | 0.990611 |
| v051 触发规则重放 | 1.204507 | 32.865 | 0.843155 | 0.979358 |

另取 24 道普通内部验证题测试原触发条件，只有两题尝试锥规划，均耗尽预算并回退。在轻载情景加权分相同，在 50% 情景额外尝试使加权分上升。上表的获益反映有残余的特定子集。[24 题明细](runs/20261202_internal24/summary.json)

## 复现

```powershell
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$python = './project/.venv/Scripts/python.exe'
$versions = 'project/ml/initial_placement/experiments/versions'
$version = "$versions/v051_residual_cone"
$module = 'project.ml.initial_placement.experiments.versions.v051_residual_cone'
$run = Get-Date -Format 'yyyyMMdd_HHmmss'
$work = "project/.tmp-v051-$run"
& $python -B -X utf8 -m "$module.audit" --output "$work/internal24.json"
& $python -B -X utf8 project/scripts/test_optimizer.py --optimizer "$version/my_optimizer.py" --case-ids 0 49 99 --threads 2 --require-feasible
$source = "$version/timing_probe"
$probe = "$versions/paired_residual_$run"
New-Item -ItemType Directory -Path $probe, $work -Force | Out-Null
foreach ($name in @('my_optimizer.py', 'DESIGN.md', 'CHECKPOINTS.json')) {
    Copy-Item -LiteralPath (Join-Path $source $name) -Destination $probe
}
$env:FLOORSET_TIMING_TRACE = [IO.Path]::GetFullPath("$work/paired.jsonl")
& $python -B -X utf8 project/scripts/test_optimizer.py --optimizer "$probe/my_optimizer.py" --all --threads 2 --require-feasible --no-snapshot --export-dir "$work/official"
if ($LASTEXITCODE -ne 0) { throw 'Paired evaluation failed' }
& $python -B -X utf8 "$source/report.py" --trace "$work/paired.jsonl" --official "$work/official" --output "$work/paired_summary.json"
```

# v050 参考墙图与局部 ECBL 搜索

## 官方公开验证集

冻结 [配置与源码指纹](SELECTION.json) 后，使用统一入口在 CPU 两线程顺序运行 100 题。配对时两路共用同一次 Transformer、合法化和 v049 几何输出。两路分别计入输出转换，v050 计入全部 ECBL 搜索耗时，探针日志和评分在计时之外。含时列使用官方 Alpha 历史逐题中位数。

| 运行 | 版本 | 加权布局 Cost（R=1）↓ | 加权含时 Cost ↓ | 完整求解秒数 | 硬合法 |
| --- | --- | ---: | ---: | ---: | ---: |
| 同起点配对 | v049 | 1.025492 | 0.719838 | 90.082 | 100/100 |
| 同起点配对 | v050 | **1.025061** | **0.719668** | 90.278 | 100/100 |
| 正式入口独立运行 | v050 | 1.024869 | 0.717408 | 65.164 | 100/100 |

相对同起点 v049，布局 Cost 降低 **0.0421%**，含时 Cost 降低 **0.0236%**。后置拓扑阶段共用 0.195 秒，在 14 道存在可移动目标的题上共评估 531 个候选。第 75 题有 96 个模块，交换第 59、72 号模块后消除 1 个贴边违反，单题布局 Cost 从 1.176518 降到 1.136656。其余 99 题保留基线坐标。全批贴边违反从 21 降到 20，分组为 16，MIB 为 0，每题逐项通过比较。配对中时间倍率触底数从 95 变为 94，含时分已经计入此变化。[配对明细](runs/20261202_public_paired/summary.json)

独立运行的 100 题时间倍率均触底。墙钟预算会随当时主机负载影响基线几何输出，算法收益以上面的同起点配对为准。[独立统一入口](runs/v050_ecbl_slot_search__my_optimizer__cases_all100__20261202_031953_894234_seed20261011/summary.json) · [独立含时重算](runs/v050_ecbl_slot_search__my_optimizer__cases_all100__20261202_031953_894234_seed20261011/alpha_summary.json)

## 内部验证

旧试跑的 24 题和另一批无重叠的 36 题覆盖 12 个模块规模。每题从同一次 v049 几何输出起跑，基础布局、仅房间交换、允许局部分界线移动三者共用前置时间。用官方评分器复核两类结果的硬约束和实际软违反。

| 样例 | 方法 | 布局 Cost（R=1）↓ | 求解秒数 | v049 时间占中位数 20% 情景 ↓ | v049 时间占中位数 50% 情景 ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| 24 题 | v049 | 1.150906 | 17.394 | 0.805634 | 0.934826 |
| 24 题 | 固定房间交换 | 1.150906 | 17.481 | 0.805634 | 0.935907 |
| 24 题 | v050 | **1.149319** | 17.454 | **0.804524** | **0.934197** |
| 36 题 | v049 | 1.150448 | 26.414 | 0.805314 | **0.934454** |
| 36 题 | 固定房间交换 | 1.150448 | 26.568 | 0.805314 | 0.935493 |
| 36 题 | v050 | **1.149998** | 26.523 | **0.804999** | 0.934720 |

新墙图在 60/60 个布局上构造成功，覆盖上一轮报错的 29、115、120 模块题。原 v049 有墙钟预算，同一题重跑的布局可能随主机状态变化。冻结版这次遇到并修复了旧解码器的两个锚点冲突。合成回归分别固定了坐标网格微交叠和沿墙图累加跨越锚点容差的输入。固定尺寸的相邻房间交换消除了 3 个分组违反，赢家分别为 101、29、90 模块。贴边、分组、MIB 违反均逐题逐项检查。[24 题摘要](runs/20261202_internal24/summary.json) · [36 题摘要](runs/20261202_internal36/summary.json)

新版与旧 ECBL、固定 room、精确几何和归档相关的 58 项单元测试通过。

## 复现

```powershell
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$python = './project/.venv/Scripts/python.exe'
$versions = 'project/ml/initial_placement/experiments/versions'
$version = "$versions/v050_ecbl_slot_search"
$module = 'project.ml.initial_placement.experiments.versions.v050_ecbl_slot_search'
$run = Get-Date -Format 'yyyyMMdd_HHmmss'
$work = "project/.tmp-v050-$run"
& $python -B -X utf8 -m unittest project.tests.test_reference_ecbl_slots
& $python -B -X utf8 -m "$module.audit" --output "$work/internal24.json"
& $python -B -X utf8 -m "$module.audit" --per-scale 3 --seed 2026120251 --output "$work/internal36.json"
& $python -B -X utf8 project/scripts/test_optimizer.py --optimizer "$version/my_optimizer.py" --all --threads 2 --require-feasible
$source = "$version/timing_probe"
$probe = "$versions/paired_ecbl_$run"
New-Item -ItemType Directory -Path $probe, $work -Force | Out-Null
foreach ($name in @('my_optimizer.py', 'DESIGN.md', 'CHECKPOINTS.json')) {
    Copy-Item -LiteralPath (Join-Path $source $name) -Destination $probe
}
$env:FLOORSET_TIMING_TRACE = [IO.Path]::GetFullPath("$work/paired.jsonl")
& $python -B -X utf8 project/scripts/test_optimizer.py --optimizer "$probe/my_optimizer.py" --all --threads 2 --require-feasible --no-snapshot --export-dir "$work/official"
if ($LASTEXITCODE -ne 0) { throw 'Paired evaluation failed' }
& $python -B -X utf8 "$source/report.py" --trace "$work/paired.jsonl" --official "$work/official" --output "$work/paired_summary.json"
```

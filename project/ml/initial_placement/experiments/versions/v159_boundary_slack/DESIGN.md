# v159 放宽贴边时直接惩罚边距

v158 的内部验证集上有大规模样例在严格贴边无解时退回扫描线候选。原投影把边距平方加入目标，靠近边界时梯度趋近零，许多很小的缝隙都会计入贴边违规。等位置 QP 修复时，前面选错的候选已经被丢弃。

本版继承 v158 稀疏投影、共享形状、v142 起点、v048 一次精确形状精修、v020 FP32 权重和全部硬合法检查。仅在贴边放宽的投影中增加线性边距罚项。布局本身约束 x ≥ 0、x+w ≤ W、y ≥ 0、y+h ≤ H，四种边距天然非负。每个指定方向增加 2 倍边距，与 v053 位置 QP 首轮贴边权重相同。固定尺寸产生的常数不影响最优解，共享尺寸的系数逐块累加。无需新变量、额外投影或任何参考布局。

目标是降低官方本地布局 Cost 和主含时情景估分。只在内部验证集选择方案。距离仍是离散违反次数的近似，拐角计两个方向，不能保证每题改进。几何阶段有墙钟预算，时钟波动会影响结果。

## 内部验证集

每题轮换版本先后顺序，Windows CPU 两线程。预热使用单独的内部验证集样例，构造耗时在 [VALIDATION.json](VALIDATION.json) 中单列。不同批次机器速度有明显变化，表中只比较同批数据。布局列是 R=1 加权 Cost，时间代理按模块规模匹配 Alpha 时间并乘 0.2610230631。

| 批次 | 版本 | 布局 Cost | 含时代理 Cost | 完整 solve 秒 |
|---|---|---:|---:|---:|
| 开发 36 题 | v156 | 1.194375 | 0.857689 | 13.084 |
| 开发 36 题 | v159 | 1.178640 | 0.825540 | 10.753 |
| 复核 72 题 | v057 | 1.226566 | 1.234582 | 138.550 |
| 复核 72 题 | v156 | 1.291255 | 1.167323 | 87.055 |
| 复核 72 题 | v159 | 1.242713 | 1.065189 | 76.757 |

36 题来自 v157 的既有开发样例。出现扫描线回退的 120 模块样例在 v159 中剩余 2 个贴边违规，Cost 为 1.233525，同批 v156 为 1.187095。[v158 失败记录与稀疏投影原理](../v158_sparse_projection/DESIGN.md)。

复核排除了开发样例及本地历史记录中合计 551 个样例组，固定种子 2026121302，从 12 种规模各抽 6 题。三版共 216 次均硬合法、坐标非负。相对 v156，v159 的布局 Cost 有 66 题降低，2 题差异在 10⁻⁶ 内，4 题升高。贴边违规总数由 78 降至 46，分组违规由 25 降至 16，MIB 违规均为 290。加权布局 Cost 比 v057 高 1.32%，在项目 5% 限额内。完成内部复核后冻结 v159 代码、权重及预算。

## 官方公开验证集

先用第 0、49、99 题验证接口与硬合法性。随后每版在独立进程中完整求解 100 题，第二轮交换运行顺序。两轮共 400 次均硬合法、坐标非负且原坐标重评分一致。主时间情景使用历史 Alpha 逐题中位时间乘 0.2610230631，实际比赛的跨提交中位时间未知。表内时间只累计官方逐题 solve。

| 轮次 | 版本 | 布局 Cost（R=1） | 主含时情景估分 | 完整 solve 秒 |
|---|---|---:|---:|---:|
| 正序 1 | v156 | 1.079533 | 1.025330 | 125.975 |
| 正序 2 | v159 | 1.064506 | 0.750248 | 28.554 |
| 反序 1 | v159 | 1.064503 | 0.750300 | 29.344 |
| 反序 2 | v156 | 1.069296 | 0.761572 | 33.919 |

两轮布局 Cost 均值从 1.074415 降至 1.064504，降低 0.92%。正序时 v156 的完整耗时异常高，最后几题明显变快。两轮全部保留，不能据耗时均值推断稳定加速幅度。反序时 v159 比 v156 快 13.49%，布局 Cost 降低 0.45%，主含时情景估分降低 1.48%。已有原生缓存时另开新进程，各测一次构造，v156 为 4.283 秒，v159 为 4.549 秒，均不含模块导入。

按布局 Cost 逐题比较，正序 82 题改善、1 题持平、17 题回退，反序分别为 81、1、18 题。反序中，加权正线长差距从 3.60% 降至 3.25%，加权正面积差距从 4.94% 降至 3.89%。贴边违规总数从 36 降至 28，分组违规从 24 增至 28，加权相对违规率从 1.21% 升至 1.29%。例如第 96 题的分组违规增至 5 个，单题 Cost 从 1.127270 增至 1.253828。公开结果仅用于验收，不再据此更改参数。

以下为当时的Windows CPU候选结论：尚无同批A100验收，`SELECTED.json` 中的 v156 保持原样。本地完整输出在 `project/.tmp-v158/` 下的 `smoke/`、`forward/`、`reverse/`，Git 仅保留汇总和指纹。全套 301 项单元测试通过，其中 8 项覆盖新投影和贴边处理。

## 复现

从仓库根目录运行。使用 [GUIDE.md](../../../../../GUIDE.md) 所述 v020 权重和独立 Clarabel 0.11.1 后端，保留基础环境的 0.9.0。本机沿用此前已安装的独立目录。模型初始化及合成预热在 solve 外完成，实际输入的推理、合法化、精修和输出都计入 solve。

```powershell
$py = '.\project\.venv\Scripts\python.exe'
$env:FLOORSET_DEVICE = 'cpu'
$env:FLOORSET_CLARABEL011_PATH = (Resolve-Path 'project/.tmp-v157-deps/clarabel').Path
$env:NUMBA_CACHE_DIR = (Resolve-Path 'project/.tmp-v157-cache').Path
$versions = 'project/ml/initial_placement/experiments/versions'
$entry = "$versions/v159_boundary_slack/my_optimizer.py"
& $py -B -X utf8 -m unittest project.tests.test_sparse_projection -v
& $py -B -X utf8 project/scripts/test_optimizer.py --optimizer $entry --case-ids 0 49 99 --threads 2 --require-feasible --no-snapshot
$batch = 'project/.tmp-cpu-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
foreach ($name in 'v156_cached_position', 'v159_boundary_slack') {
    $out = "$batch/$name"
    & $py -B -X utf8 project/scripts/test_optimizer.py --optimizer "$versions/$name/my_optimizer.py" --all --threads 2 --require-feasible --no-snapshot --export-dir $out
    if ($LASTEXITCODE -ne 0) { throw "Validation failed for $name" }
    & $py -B -X utf8 project/model_test/timing_reference/score_scenarios.py --summary "$out/summary.json" --output "$out/scenarios"
}
```

第二轮交换 `foreach` 中的版本顺序并创建新批次目录。原始输出中的 `summary.json` 记录逐题完整 solve 时间和重评分状态，`diagnostics.json` 给出各项差距和违规数，`solutions.json` 保存原坐标，`scenarios/scenarios.json` 保存各时间情景结果。

## 文件介绍

- `my_optimizer.py` 增加放宽分支的线性目标，复用 v158 的实例私有求解器。
- `CONFIG.json` 保存预算与边距权重，`CHECKPOINTS.json` 指向共享权重。
- `VALIDATION.json` 记录当前及依赖源码指纹、内部配对、官方公开验证集复核和时间情景。
- `../../../../../tests/test_sparse_projection.py` 覆盖空连接、线长模型、面积锥、软约束与固定块。
- `runs/` 保存本机生成的评测记录。


## A100补充验收（2026-12-16）

冻结本版原推理源码、预算及权重，单A10080GB PCIe、2线程、各版三轮完整官方公开100题。第二批同机v159/v160的solve均值分别15.908400/16.002674秒，布局R=1 Cost为1.056334347/1.055322952，主时间情景Cost为0.739721010/0.739212914。v160布局与含时Cost小幅改善，耗时接近，不能把增加搜索预算的作用单独归因于学习排序。

两批1800次均硬合法、非负并原坐标重评分一致；时间项和三个新进程初始化单列。v156第三轮较高耗时保留在统计中。推理代码按c0dce960冻结，原larger12.npz由dbed71e发布并核验SHA，未训练或重写权重。主情景仍是Alpha逐题时间×0.2610230631的估算，不是隐藏或排行榜实分。部署入口保持原SELECTED.json。

[同A100完整比较与时间项](../../../../../model_test/v159_v160_a100/RESULTS.md) · [本轮协议与逐文件说明](../../../../../model_test/v159_v160_a100/README.md)。具体三轮、公式项、初始化、源码/权重SHA与局限见报告，原CPU结果保持历史口径。

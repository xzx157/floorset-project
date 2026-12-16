# v160 叠加 ECBL 局部动作 Q 策略

基于冻结的 v159，保留第一阶段全部输出。追加第二阶段 v067，在剩余贴边或分组违反处做有预算上限的 ECBL 搜索。只使用 solve 参数，不读取标签。无候选或不能通过硬合法和质量保护时原样返回。先用内部验证集比较原版、同预算规则和拟合 Q 策略，再冻结权重和预算进入官方公开验证集。重要局限是额外搜索时间与代理质量并不总能转换成含时得分收益。

## 入口与预算

`my_optimizer.py` 继承 v159，沿用 v050 的房间搜索。只在当前实例的函数作用域内保留已解码的 ECBL 墙图。原搜索若已接受动作，旧墙图就失效。仅当原搜索报告仍有贴边或分组违反时调用 [v067](../../../../layout_refinement/experiments/versions/v067_ecbl_room_q/DESIGN.md)，每题最多尝试 12 次，首次验收通过即停止。搜索明细保存在 `last_diagnostics["ecbl"]["room_q"]`，父搜索的 `accepted`、`soft_after` 仍指父搜索结束时的状态。

`CHECKPOINTS.json` 记录两阶段权重路径。仓库跟踪 v067 的 [larger12.npz](../../../../layout_refinement/experiments/versions/v067_ecbl_room_q/checkpoints/larger12.npz)，v020 的第一阶段权重仍需在本机准备。训练仅用审计后的内部分片。432 个训练初值、72 题内部验证集开发和去重后 125 题独立复核见 [TRAINING.json](../../../../layout_refinement/experiments/versions/v067_ecbl_room_q/TRAINING.json)。独立复核中，v159 布局 Cost 为 1.197710，学习策略为 1.195367，同预算规则为 1.193546。现有证据支持增加局部搜索，仍无法确认学习策略的排序优势。

## 官方公开验证集

Windows CPU，2 线程。先通过 0、49、99 的冒烟检查，再按 v159 → v160 → v160 → v159 顺序各测完整 100 题。下表布局 Cost 使用官方本地 RuntimeFactor=1，主含时情景按 Alpha 中位时间乘 0.2610230631 估算。估分受机器状态和逐题用时影响，比赛中的跨提交时间中位数未知。

| 顺序 | 版本 | 布局 Cost | 主含时估计 | 完整 solve 秒 | 贴边违反 | 分组违反 |
|---|---|---:|---:|---:|---:|---:|
| 正序 | v159 | 1.064904 | 0.749329 | 28.292 | 28 | 29 |
| 正序 | v160 | 1.058982 | 0.749529 | 29.381 | 25 | 24 |
| 反序 | v160 | 1.056721 | 0.746434 | 29.249 | 25 | 23 |
| 反序 | v159 | 1.064499 | 0.752134 | 29.747 | 28 | 28 |
| 均值 | v159 | 1.064701 | 0.750732 | 29.019 | 28 | 28.5 |
| 均值 | v160 | **1.057851** | **0.747981** | 29.315 | 25 | 23.5 |

四轮 400 次均硬合法、坐标非负、原坐标重评分一致，MIB 违反为零。平均布局 Cost 降低 0.64%，完整求解耗时增加 1.02%，主含时估分降低 0.37%。首轮主含时估分上升 0.000200，改善幅度对计时波动敏感。单独在两个新进程构造优化器，v159 为 4.640 秒，v160 为 4.607 秒，均不含导入且不计入 solve。

两次 v160 都有 21 题进入学习搜索，均在 31、36、54、57、75、96、99 接受动作，包括 3 次插入空房、3 次交换、1 次切分，7 题相对当轮 v159 都改善。新增搜索分别耗时 0.174、0.169 秒。按 10⁻⁶ 容差，整轮相对 v159 的改善、持平、退化数分别是 7/92/1 和 10/89/1。第一阶段有墙钟预算，独立进程间也可能出现布局差异。正序退化的 88 题未进入学习搜索。上述历史两轮仅支持本机CPU比较；当时A100推荐保持v156。

## 本机验证

从仓库根目录运行，沿用 v159 的私有 Clarabel 0.11.1 与 Numba 缓存。本轮使用 `--no-snapshot` 并向独立目录导出完整记录。保留快照时可去掉此参数，输出位于 `runs/`。完整坐标和日志留在本机，源码指纹、两轮统计和复核摘要见 [VALIDATION.json](VALIDATION.json)。合成测试见 [test_ecbl_room_q.py](../../../../../tests/test_ecbl_room_q.py)。

```powershell
$py = ".\project\.venv\Scripts\python.exe"
$env:FLOORSET_DEVICE = "cpu"
$env:FLOORSET_CLARABEL011_PATH = (Resolve-Path "project/.tmp-v157-deps/clarabel").Path
$env:NUMBA_CACHE_DIR = (Resolve-Path "project/.tmp-v157-cache").Path
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = "2"
$v = "project/ml/initial_placement/experiments/versions/v160_ecbl_room_q"
& $py -B -X utf8 project/scripts/test_optimizer.py --optimizer "$v/my_optimizer.py" --case-ids 0 49 99 --threads 2 --require-feasible --no-snapshot
& $py -B -X utf8 project/scripts/test_optimizer.py --optimizer "$v/my_optimizer.py" --all --threads 2 --require-feasible --no-snapshot --export-dir "$v/runs/replay"
& $py -B -X utf8 project/model_test/timing_reference/score_scenarios.py --summary "$v/runs/replay/summary.json" --output "$v/runs/replay/scenarios"
```


## A100补充验收（2026-12-16）

冻结本版原推理源码、预算及权重，单A10080GB PCIe、2线程、各版三轮完整官方公开100题。第二批同机v159/v160的solve均值分别15.908400/16.002674秒，布局R=1 Cost为1.056334347/1.055322952，主时间情景Cost为0.739721010/0.739212914。v160布局与含时Cost小幅改善，耗时接近，不能把增加搜索预算的作用单独归因于学习排序。

两批1800次均硬合法、非负并原坐标重评分一致；时间项和三个新进程初始化单列。v156第三轮较高耗时保留在统计中。推理代码按c0dce960冻结，原larger12.npz由dbed71e发布并核验SHA，未训练或重写权重。主情景仍是Alpha逐题时间×0.2610230631的估算，不是隐藏或排行榜实分。部署入口保持原SELECTED.json。

[同A100完整比较与时间项](../../../../../model_test/v159_v160_a100/RESULTS.md) · [本轮协议与逐文件说明](../../../../../model_test/v159_v160_a100/README.md)。具体三轮、公式项、初始化、源码/权重SHA与局限见报告，原CPU结果保持历史口径。

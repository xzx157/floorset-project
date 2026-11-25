# v010/v028 布局效果配对评测

评测的是目前实际保存的新观测策略：v010 的 13/36 维输入，父权重 v007，额外 2 次更新、4 条轨迹、32 个交互步。没有在本次评测中继续训练或依据内部/公开结果选择其他权重。观测范围和权重接入验证见 [v010 RESULTS](../ml/layout_refinement/experiments/versions/v010_soft_observation/RESULTS.md)。

## 比较设置

- 数据为受审计的内部验证集，沿用历史配对样例选择：21、40、60、80、101、120 模块，各 4 例，共 24 题，选择种子 20261125。此批已用于历史开发，不作为新的未见泛化证据。
- 每题搜索种子固定为 0、1，形成 48 组配对。每题只生成一次 GroupFlow 初值，各方法与种子复用同一份布局和允许输入。
- 比较 GroupFlow 原始布局、固定初始拓扑的一次尺寸搜索、旧 v027 等价策略和新 v028 等价策略。旧/新策略使用完全相同的搜索配置、近零温尺寸评价、10 秒二阶段上限与 400 次几何调用上限。方法顺序轮换，顺序运行，两个计算线程。
- 固定拓扑组只做一次尺寸评价，最多 517 个尺寸试探、16 次 LP，可能提前结束；它与 PPO 共享上限，但并非使用相同 LP 数。新旧 PPO 的实际评价数、LP 次数和耗时均单独记录。
- 官方公式在求解完成后打分，固定 RuntimeFactor=1。参考矩形与参考指标不传入策略。额外检查输入硬约束与非负坐标，失败和异常不丢弃。
- 耗时字段为共享初值生成、输入适配与二阶段调用之和；模型加载单列，官方评分与结果序列化不计入。该内部组件计时不作为比赛实测时间；正式入口的完整计时仍以统一 `test_optimizer.py` 为准。

## 实测结果

下表汇总 24 题 × 2 个种子的 48 组运行，Cost 使用官方 `exp(N/12)` 权重，越低越好。所有方法均 48/48 硬合法，无运行异常。

| 方法 | 加权 Cost ↓ | 平均组件求解秒数 | LP 次数 | 总软违反数 |
|---|---:|---:|---:|---:|
| GroupFlow 初值 | 5.082787 | 2.918 | 0 | 870 |
| 固定拓扑，尺寸搜索一次 | 4.242967 | 4.915 | 768 | 860 |
| 旧 PPO，v007 权重与 v027 调度 | 4.242200 | 9.845 | 3,159 | 858 |
| 新 PPO，v010 权重与 v028 调度 | **4.241397** | 9.924 | 3,101 | 856 |

新版相对旧版的加权 Cost 下降 **0.01894%**，相对固定拓扑单次尺寸优化下降 **0.03701%**。相对 GroupFlow 的 16.55% 改善主要已经由尺寸优化获得，不能全归给新增软约束观测。新版平均组件求解时间多约 0.079 秒（0.80%）；该差异混合了观测开销、不同搜索轨迹和原生求解波动，不是独立的开销消融。

新旧配对为 **3 胜、44 平、1 负**；44 组不仅 Cost 相同，最终矩形坐标也在 1e-8 容差内相同。新版最终 Boundary/Grouping/MIB 违反总数为 536/114/206，旧版为 537/115/206。新增观测已产生少量有效选择，但本次没有 MIB 改善证据。

两个种子分别统计：

| 搜索种子 | 固定拓扑 Cost | 旧 PPO Cost | 新 PPO Cost |
|---|---:|---:|---:|
| 0 | 4.245767 | 4.245126 | 4.244718 |
| 1 | 4.240167 | 4.239274 | 4.238076 |

旧策略种子 0 的 24 例 Cost 与历史不限时对照逐例一致，独立重算加权分与汇总一致，评测前后检查点指纹未变化。

## 分规模表现

各规模包含 4 题 × 2 种子。相同规模内权重相同，下表为对应均值。

| 模块数 | 旧 PPO Cost | 新 PPO Cost | 观察 |
|---:|---:|---:|---|
| 21 | 3.255923 | 3.258692 | 一组回退 |
| 40 | 2.823792 | 2.809457 | 一组改善 |
| 60 | 3.221008 | 3.221008 | 完全相同 |
| 80 | 3.121806 | 3.094161 | 两组改善 |
| 101 | 2.474296 | 2.474296 | 完全相同 |
| 120 | 4.654045 | 4.654045 | 完全相同 |

这批题的 101/120 模块合计约占 96.48% 评分权重，两种策略在这 16 组中均保留初始拓扑尺寸优化结果。因此中小规模的局部改善对加权总分影响有限。

四组有变化的具体情况如下，布局索引是内部分片索引，不是官方公开用例编号：

| 模块数 / 布局索引 / 种子 | 旧 → 新 Cost | 软违反变化 | 几何变化 |
|---|---|---|---|
| 21 / 46 / 1 | 3.506567 → 3.528719 | 11 → 11 | 线长 gap 略降，但面积 gap 从 0.1942 升到 0.2223；新版未取得旧策略的拓扑收益 |
| 40 / 18 / 0 | 2.800418 → 2.685732 | 11 → 11 | 面积 gap 从 0.2667 降到 0.1561，线长 gap 略降 |
| 80 / 2 / 1 | 3.740472 → 3.572476 | Grouping 6 → 5 | 面积 gap 降低，线长 gap 略升 |
| 80 / 7 / 0 | 2.800171 → 2.747010 | Boundary 11 → 10 | 面积和线长 gap 均上升，但少一次软违反使官方 Cost 降低 |

当前权重只有 32 个新增交互步，未充分训练；迁移后原有参数也继续更新。这是两个实际版本的效果比较，不能单独证明收益完全来自输入改动，也不能由此认定完整软观测无效。当前结论是**局部收益可见，整体提升很小，大规模拓扑收益仍缺失**。

## 复现与数据

从仓库根目录运行，每次使用新输出目录：

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
& .\project\.venv\Scripts\python.exe -B -X utf8 -m project.scripts.benchmark_soft_observation --output-dir project/ml/layout_refinement/experiments/benchmarks/soft-observation-effect-recheck --seeds 0 1
```

[benchmark_soft_observation.py](../scripts/benchmark_soft_observation.py) 固定检查新旧搜索/几何配置相同，记录源码、检查点和数据审计指纹，结束时确认权重未变化。`records.jsonl` 逐组保存指标与调用预算，`layouts.jsonl` 保存实际布局，`summary.json` 汇总按种子和规模的结果及新旧胜/平/负。完整输出留在本机 `project/ml/layout_refinement/experiments/benchmarks/soft-observation-effect-20261123/`，不进入 Git。

本次 `summary.json` 的 SHA-256 为 `ded13b45e629712bcfa431385ccd19840525b003584957137f17e8b0a0317e1d`。旧/新检查点 SHA-256 分别为 `2b7f04807cce4809e108fdeb68b64e358c327cc90288cb66f08cfb2c8bdc133c`、`8b91138141e8f84bc55f8524cc20c22bf21a727b3c49e48dadc9511a9edea092`。

## 实际布局对照

[布局图](https://github.com/xzx157/floorset-project/blob/7a446fa/project/ml/layout_refinement/experiments/benchmarks/soft-observation-effect-20261123/layout_comparison.png) 依次展示最大 Cost 下降、最大回退及一个 120 模块样例。每行新旧使用同一坐标范围，颜色保持模块对应，虚线为实际 block 外接框；B/G/M 表示 Boundary/Grouping/MIB 违反数。这些是按规则选出的例子，不代表所有题的平均收益。

用 [plot_soft_observation.py](../scripts/plot_soft_observation.py) 在完整报告生成后导出图，默认拒绝覆盖已有图片：

```powershell
& .\project\.venv\Scripts\python.exe -B -X utf8 -m project.scripts.plot_soft_observation project/ml/layout_refinement/experiments/benchmarks/soft-observation-effect-recheck
```

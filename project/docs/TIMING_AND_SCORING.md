# 评分与计时口径

当前完整公开 100 例：**官方本地 R=1 分 1.0990497046；官方 Alpha 历史逐例时间参考估分 0.7794858204**。100/100 硬合法、100/100 非负、保存坐标后官方重评分一致。后者达到本轮 ≤0.8 目标，但不是组织方榜单成绩。[全部指标和分数贡献](../ml/initial_placement/experiments/versions/v005_neural_physics/RESULTS.md)

## 官方公式

```text
h = max(0, HPWL / HPWL_reference - 1)
a = max(0, bbox_area / area_reference - 1)
Q = 1 + 0.5 * (h + a)
Vrel = (Boundary + Grouping + MIB 违反数) / 该例可能违反上限
P = exp(2 * Vrel)
R = 本提交该例 solve 秒数 / 该例参赛提交时间中位数
T = max(0.7, max(0.01, R)^0.3)
C = min(Q * P * T, 9.999999)   # 硬合法；否则 C=10
Score = sum(exp(n/12) * C) / sum(exp(n/12))
```

边界按违反模块计，Grouping 按各组连通分量数减一计，MIB 按各组不同宽高数减一计。分母为有边界条件模块数及两类组各自成员数减一的合计。分母为零时相对违反率为零。优于参考的线长和面积不产生负奖励；不同因子的加权均值不能直接相乘代替逐例计分。正式理论下限为 0.7；官方本地固定 R=1，下限为 1.0。

[官方评分说明](https://github.com/IntelLabs/FloorSet/blob/main/iccad2026contest/README.md#scoring)；本项目调用原评测器函数，不修改评分文件。

## Alpha 官方时间的使用范围

[赛事 Problem C 页面](https://www.iccad-contest.org/2026/Problems.html)发布的[Alpha 时间表](https://drive.google.com/file/d/1bo0VBOLZ0yrW8OIKv3vT6gaf3bIb_aZD/view)对应同一公开 100 例。`test_id` 严格匹配，不按近似规模套用。原始文件及字节指纹见 [official/README.md](official/README.md)。隐藏 Beta 数据不同，不使用 Beta 时间。

中位数是历史固定值。新一轮提交后的中位数、比赛机器与当前服务器不同，最终成绩仍需组织方运行。不能把参考估分写成正式参赛排名。官方 Alpha 表的中位秒数合计为 464.078，但计算时必须逐例相除，不能用总秒数之比代替。

当前按官方规模权重：h=2.817803%，a=2.635069%，Vrel=3.001939%，Q=1.02726436，P=1.06958288，R=0.14099546，T=0.70721078。92 例的 T 已为 0.7。全体 Boundary/Grouping/MIB 违反分别合计 83/39/0。绝对线长、参考值、面积、每例分母、权重和贡献见逐例 CSV。

仅质量部分为 1.02726436；加入软约束后为 1.09904970；加入实际 Alpha 时间项后为 0.77948582。保持布局不变而时间项全部到下限，分数为 0.76933479，纯加速最多再省约 0.01015，主要改进空间已转向约束和布局质量。

## 计时边界与速度

官方 Q14/Q28 将库初始化和权重加载排除在计时外。`ContestEvaluator.evaluate()` 在构造模型后，以 `time.time()` 包住完整 `solve()`。本版计入输入编码、网络、CPU/GPU 传输、连续优化、锥规划、全部并行候选和最终检查；评分、数据加载、坐标保存另计。网络输出到 NumPy 时 GPU 已同步，线程池所有工作完成后才返回。固定合成签名的 Numba 编译在构造阶段，不使用测试样例。

| 项目 | v005 秒 |
|---|---:|
| 全部 solve | 58.218777 |
| 单例均值 / 中位数 | 0.582188 / 0.326114 |
| 单例 P95 / 最大值 | 1.870389 / 4.164448 |
| 整个评测流水线 | 91.471624 |
| 新进程模块导入，不含 torch 导入 | 0.833830 |
| 新进程模型构造，含合成预编译 | 2.850479 |

一张 NVIDIA A100 80GB PCIe；PyTorch 2 线程、BLAS 1 线程，候选搜索最多两路并行。独立初始化是单次新进程测量，受缓存影响。GPU UUID、运行依赖与初始化实测见 `INITIALIZATION.json`，正式条件与指纹见 `config.json`。

## 历史记录与合规更正

| 版本 | 本地 R=1 分 | solve 总秒数 | 说明 |
|---|---:|---:|---|
| v003 同入口复测 | 1.853016 | 302.2822 | 历史公开调参及权重选择偏差保留 |
| v004 | 1.669295 | 221.5581 | 公开本地检查器未检查非负，97 例有负坐标 |
| v005 | 1.099050 | 58.2188 | 100 例硬合法且非负；代码、校准、权重验收前冻结 |

三版记录均保存原值，不覆盖。v004 按历史 Alpha 时间重算为 1.36775524，但不能称为符合官方 Q19 的成绩。v005 本地成本下降约 34.2%，solve 比 v004 减少约 73.7%。公开验证从未参与梯度更新，本轮不用于选权重或调参。数据隔离和历史局限见 [DATA_PROTOCOL.md](DATA_PROTOCOL.md)。

## 文件介绍与复现

| 文件 | 内容 |
|---|---|
| [score_report.py](../scripts/score_report.py) | 核对完整公开映射与非负坐标，调用原官方公式，生成逐例因子 |
| [alpha_median_runtimes.csv](official/alpha_median_runtimes.csv) | 原始官方 Alpha 逐例中位时间 |
| [RESULTS.md](../ml/initial_placement/experiments/versions/v005_neural_physics/RESULTS.md) | 当前各项指标、时间和贡献 |
| [score_breakdown.json](../ml/initial_placement/experiments/versions/v005_neural_physics/alpha_reference/score_breakdown.json) | 汇总及源指纹 |
| [per_case.csv](../ml/initial_placement/experiments/versions/v005_neural_physics/alpha_reference/per_case.csv) | 100 例公式各项与加权贡献 |
| [INITIALIZATION.json](../ml/initial_placement/experiments/versions/v005_neural_physics/INITIALIZATION.json) | 无测试数据的新进程初始化记录 |
| [test_optimizer.py](../scripts/test_optimizer.py) | 正式完整 solve 计时、官方验收与坐标重评分 |
| [benchmark_holdout.py](../scripts/benchmark_holdout.py) | 干净内部原始任务或明确输入变体的比较 |
| [profile_optimizer.py](../scripts/profile_optimizer.py) | 历史 v003/v004 分阶段插桩审计；v005 不支持旧阶段映射 |

服务器课程环境中，从仓库根目录执行：

```bash
"$PYTHON" -B project/scripts/score_report.py \
  --summary project/ml/initial_placement/experiments/versions/v005_neural_physics/runs/<运行名>/summary.json \
  --output project/ml/initial_placement/experiments/benchmarks/<新的重算目录>
```

重算使用已保存坐标和实测时间，不重新求解。工具拒绝覆盖、错用时间表或缺失样例；历史负坐标审计必须显式指定 `--allow-legacy-negative`，此参数仅用于识别历史问题。

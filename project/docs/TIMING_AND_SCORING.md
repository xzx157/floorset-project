# 官方公式、计时与当前结果

当前 v008 完整公开 100 例：**本地 R=1 分 1.0678162964，官方 Alpha 历史时间参考估分 0.7492275938**。100 例全部硬合法且非负，坐标重评分一致。后者不是组织方榜单成绩。[完整各项与逐例审计](../ml/initial_placement/experiments/versions/v008_guarded_polish/RESULTS.md)

## 官方公式

```text
h = max(0, HPWL / HPWL_reference - 1)
a = max(0, bbox_area / area_reference - 1)
Q = 1 + 0.5 * (h + a)
Vrel = (Boundary + Grouping + MIB 违反数) / 该例可能违反上限
P = exp(2 * Vrel)
R = 本提交该例 solve 秒数 / 该例参赛提交时间中位数
T = max(0.7, max(0.01, R)^0.3)
C = min(Q * P * T, 9.999999)   # 硬合法，否则 C=10
Score = sum(exp(N/12) * C) / sum(exp(N/12))
```

Boundary 按违反模块计，Grouping 按各组连通分量数减一计，MIB 按各组不同宽高数减一计。分母为有边界条件的模块数，加两类组各自成员数减一。分母为零时 Vrel 为零。优于参考不产生负奖励，因子加权均值不能直接相乘。

[官方评测器](../../iccad2026contest/iccad2026_evaluate.py)保持原样。正式公式理论下限 0.7；本地固定 R=1，下限为 1.0，不能混淆这两种分数。

## 使用官方历史时间

[赛事 Problem C 页面](https://www.iccad-contest.org/2026/Problems.html)发布的[Alpha 时间表](https://drive.google.com/file/d/1bo0VBOLZ0yrW8OIKv3vT6gaf3bIb_aZD/view)对应同一公开100例。`test_id=0..99` 严格匹配 `config_21..120`，原始字节和SHA见 [official/README.md](official/README.md)。不把隐藏 Beta 时间按规模套给公开 Alpha。

这是固定历史中位数，不是新一轮提交后的实际分母；服务器与比赛机器也可能不同。最终榜单须由组织方运行。464.078秒是Alpha中位数的合计，计分必须逐例相除，不能用总秒数之比替代。

## 当前各项与贡献

| 指标 | v008，官方规模权重 |
|---|---:|
| 线长正差 / 面积正差 | 2.802901% / 2.643508% |
| Q / Vrel / P | 1.02723204 / 1.790358% / 1.03923088 |
| R / T | 0.12616684 / 0.70146494 |
| Boundary / Grouping / MIB 全体合计 | 47 / 27 / 0 |
| T 已到0.7下限 | 94/100例 |
| 本地R=1 / Alpha参考估分 | 1.06781630 / **0.74922759** |

只算Q为1.02723204；加入软罚为1.06781630；加入实际Alpha时间为0.74922759。当前布局即使所有T触底也只能到0.74747141，所以纯加速最多再省约0.00175619。主要剩余空间是布局拓扑、边界、分组和神经初值。

## 时间边界

官方Q14/Q28将库初始化和权重加载排除在solve外。完整solve包括编码、网络、数据传输、全部连续优化/锥规划、并行候选结束、扫描线、局部QP及输出检查。GPU输出转CPU时已同步，线程池全部结束后返回。评分、数据加载、坐标保存和重评分另计。

| 项目 | v008秒 |
|---|---:|
| 完整solve合计 | 54.017793 |
| 单例均值 / 中位数 | 0.540178 / 0.296991 |
| P95 / 最大值 | 1.951108 / 3.314772 |
| 完整评测流水线 | 89.594552 |
| 新进程模型构造，含合成签名JIT | 7.341837 |

编译扫描线的合成微基准约32.04倍；整体solve比v005减少约7.2%，两者不是同一个倍数。编译使冷启动更慢，初始化已单列；仅用固定合成签名预编译，没有提前计算真实测试数据。

一张A100 80GB，PyTorch2线程、BLAS1线程，最多两路CPU搜索。精修软预算0.0008*N秒，原生求解/构造/抛光可能少量超出，实际耗时照常计分。软时限和原生求解器会使部分候选受宿主负载影响。阶段插桩有开销，嵌套/并行时间不可直接相加，也不据此替代正式时间。

## 质量保护和全部尝试

局部精修用 `max(1,w'/w,a'/a)*exp(2*dV)≤1` 接收改善，对未知参考值保证质量与软罚乘积不增加，**不包含新增时间**。完整公开逐例复核：相对v005没有本地成本回退，48例改善。[QUALITY_AUDIT.json](../ml/initial_placement/experiments/versions/v008_guarded_polish/QUALITY_AUDIT.json)

| 版本 | 本地R=1 | Alpha参考分 | solve秒 | 结论 |
|---|---:|---:|---:|---|
| v005 | 1.099050 | 0.779486 | 58.22 | 旧最佳 |
| v006 | 1.100594 | 0.812247 | 56.09 | 回退，保留记录 |
| v007 | 1.120565 | 0.791360 | 53.73 | 回退，保留记录 |
| v008 | **1.067816** | **0.749228** | **54.02** | 当前部署 |

v009继续精修的内部收益约0.00001而增加1.93秒，未做公开验收。旧v004有97例负坐标，其历史“100/100可行”只指公开本地检查器，未满足Q19，历史值保持原样。跨版本公开比较存在选择偏差，尚无隐藏测试结论；数据隔离见 [DATA_PROTOCOL.md](DATA_PROTOCOL.md)。

## 文件介绍与复算

| 文件 | 内容 |
|---|---|
| [score_report.py](../scripts/score_report.py) | 严格匹配100例Alpha、检查非负坐标并调用原公式 |
| [alpha_median_runtimes.csv](official/alpha_median_runtimes.csv) | 官方原始Alpha逐例中位时间 |
| [RESULTS.md](../ml/initial_placement/experiments/versions/v008_guarded_polish/RESULTS.md) | 当前完整指标与比较 |
| [score_breakdown.json](../ml/initial_placement/experiments/versions/v008_guarded_polish/alpha_reference/score_breakdown.json) | 分数贡献、计时和指纹 |
| [per_case.csv](../ml/initial_placement/experiments/versions/v008_guarded_polish/alpha_reference/per_case.csv) | 每例绝对指标、参考、R/T、权重和贡献 |
| [PROFILE.json](../ml/initial_placement/experiments/versions/v008_guarded_polish/PROFILE.json) | 原同步阶段和冷初始化审计 |
| [PROFILE_DETAILED.json](../ml/initial_placement/experiments/versions/v008_guarded_polish/PROFILE_DETAILED.json) | 增加独立精修阶段的内部插桩审计 |
| [SCANLINE_BENCHMARK.json](../ml/initial_placement/experiments/versions/v008_guarded_polish/SCANLINE_BENCHMARK.json) | 扫描线等价与微基准 |
| [test_optimizer.py](../scripts/test_optimizer.py) | 正式验收、完整solve计时和坐标重评分 |
| [benchmark_holdout.py](../scripts/benchmark_holdout.py) | 原始内部任务与明确输入变体的检查 |
| [profile_optimizer.py](../scripts/profile_optimizer.py) | GPU同步、基础求解/精修阶段和初始化审计 |

服务器课程环境，从仓库根目录执行：

```bash
"$PYTHON" -B project/scripts/score_report.py \
  --summary project/ml/initial_placement/experiments/versions/v008_guarded_polish/runs/<运行名>/summary.json \
  --output project/ml/initial_placement/experiments/benchmarks/<新的复算目录>
```

复算读取保存坐标、官方诊断和实测时间，不重新求解。工具拒绝覆盖、错用时间表或缺失样例。复现实验保留每次结果，不挑最快的一次充当唯一正式成绩。

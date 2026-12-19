# 官方 Alpha 逐题时间表

[ICCAD 2026 Problem C](https://www.iccad-contest.org/2026/Problems.html) 发布的 [Alpha 时间表](https://drive.google.com/file/d/1bo0VBOLZ0yrW8OIKv3vT6gaf3bIb_aZD/view) 包含 100 道公开题的历史运行时间。`test_id` 为 0 到 99，对应 `config_21` 到 `config_120`。时间单位为秒。估算使用 `median_runtime_s`，不使用最大值。

v160 分别报告按原 Alpha 中位数和按[缩放中位数](../../model_test/timing_reference/README.md)推算的 Cost。实际最终比赛分母取决于参赛提交，无法由历史数据直接确定。

## 文件介绍

| 文件 | 用途 |
|---|---|
| [alpha_median_runtimes.csv](alpha_median_runtimes.csv) | 官方原始逐题历史中位时间 |
| [score_report.py](../../scripts/score_report.py) | 汇总本地布局分、原 Alpha 时间估计和逐题因子 |
| [score_scenarios.py](../../model_test/timing_reference/score_scenarios.py) | 计算不同参考时间下的估计分数 |

原始 CSV 的 SHA-256 为 `804c3432febb88a8f8ee0a8c0ede4b4598a5cf3c109d68de6a6ca86f05d211bd`。

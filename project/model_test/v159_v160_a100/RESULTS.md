# v160 逐轮验证记录

完整 100 题平均求解 **16.002674 秒**，本地布局 Cost **1.055322952**，主时间情景估计 Cost **0.739212914**。估计值的定义和局限见[评分说明](../README.md)。

| 轮次 | 官方本地评测摘要 | 逐题布局与时间 | 逐题含时估计 | 五种时间情景汇总 |
|---|---|---|---|---|
| 1 | [summary.json](candidate_v160/a100/v160_20261216_matched/round_1/run/summary.json) | [scores/per_case.csv](candidate_v160/a100/v160_20261216_matched/round_1/scores/per_case.csv) | [estimated_final/per_case.csv](candidate_v160/a100/v160_20261216_matched/round_1/estimated_final/per_case.csv) | [scenarios.json](candidate_v160/a100/v160_20261216_matched/round_1/estimated_final/scenarios.json) |
| 2 | [summary.json](candidate_v160/a100/v160_20261216_matched/round_2/run/summary.json) | [scores/per_case.csv](candidate_v160/a100/v160_20261216_matched/round_2/scores/per_case.csv) | [estimated_final/per_case.csv](candidate_v160/a100/v160_20261216_matched/round_2/estimated_final/per_case.csv) | [scenarios.json](candidate_v160/a100/v160_20261216_matched/round_2/estimated_final/scenarios.json) |
| 3 | [summary.json](candidate_v160/a100/v160_20261216_matched/round_3/run/summary.json) | [scores/per_case.csv](candidate_v160/a100/v160_20261216_matched/round_3/scores/per_case.csv) | [estimated_final/per_case.csv](candidate_v160/a100/v160_20261216_matched/round_3/estimated_final/per_case.csv) | [scenarios.json](candidate_v160/a100/v160_20261216_matched/round_3/estimated_final/scenarios.json) |

在每轮 `scores/per_case.csv` 中，`local_cost` 为时间因子固定为 1 时的成本。`time_factor` 与 `alpha_reference_cost` 使用原 Alpha 时间。主情景的时间因子和逐题成本需在 `estimated_final/per_case.csv` 中筛选 `scenario = primary_final_estimate`，按 `test_id` 与对应的 `normalized_weight` 合并。

[批次核验](a100/v160_20261216_matched/RESULTS.md) 说明如何使用已发布摘要重算估计分数。[机器可读结果](../v160.json) 提供完整精度。

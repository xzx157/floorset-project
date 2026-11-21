# 实验版本与测试索引

每行对应一次测试。机器学习版本的本地模型权重另存于 checkpoints/。
点击版本查看方案，点击运行查看 summary.json；同一对比组的成功运行可直接比较。

| 版本 / 设计 | 运行 / 结果 | 样例 | 种子 | 线程 | 流程 | 合法数 | 成本总分 | 求解秒数合计 | 对比组 |
|---|---|---|---|---|---|---|---|---|---|
| [v003_transformer](versions/v003_transformer/DESIGN.md) | [v003_transformer__my_optimizer__cases_all100__20261121_030747_472827_seed20261011](versions/v003_transformer/runs/v003_transformer__my_optimizer__cases_all100__20261121_030747_472827_seed20261011/summary.json) | 全部100例 | 20261011 | 2 | 通过 | 100/100 | 1.853016 | 301.500 | 485a7aeeeac9 |
| [v003_transformer](versions/v003_transformer/DESIGN.md) | [v003_transformer__my_optimizer__cases_all100__20261121_125948_450716_seed20261011](versions/v003_transformer/runs/v003_transformer__my_optimizer__cases_all100__20261121_125948_450716_seed20261011/summary.json) | 全部100例 | 20261011 | 2 | 通过 | 100/100 | 1.853016 | 302.282 | 457ae680c527 |
| [v004_compact](versions/v004_compact/DESIGN.md) | [v004_compact__my_optimizer__cases_all100__20261121_124514_622382_seed20261011](versions/v004_compact/runs/v004_compact__my_optimizer__cases_all100__20261121_124514_622382_seed20261011/summary.json) | 全部100例 | 20261011 | 2 | 通过 | 100/100 | 1.669295 | 221.558 | 457ae680c527 |
| [v005_neural_physics](versions/v005_neural_physics/DESIGN.md) | [v005_neural_physics__my_optimizer__cases_all100__20261121_142558_119849_seed20261011](versions/v005_neural_physics/runs/v005_neural_physics__my_optimizer__cases_all100__20261121_142558_119849_seed20261011/summary.json) | 全部100例 | 20261011 | 2 | 通过 | 100/100 | 1.099050 | 58.219 | 457ae680c527 |
| [v006_constraint_polish](versions/v006_constraint_polish/DESIGN.md) | [v006_constraint_polish__my_optimizer__cases_all100__20261121_151601_779954_seed20261011](versions/v006_constraint_polish/runs/v006_constraint_polish__my_optimizer__cases_all100__20261121_151601_779954_seed20261011/summary.json) | 全部100例 | 20261011 | 2 | 通过 | 100/100 | 1.100594 | 56.088 | 457ae680c527 |
| [v007_budget_proxy](versions/v007_budget_proxy/DESIGN.md) | [v007_budget_proxy__my_optimizer__cases_all100__20261121_154943_687600_seed20261011](versions/v007_budget_proxy/runs/v007_budget_proxy__my_optimizer__cases_all100__20261121_154943_687600_seed20261011/summary.json) | 全部100例 | 20261011 | 2 | 通过 | 100/100 | 1.120565 | 53.732 | 457ae680c527 |
| [v008_guarded_polish](versions/v008_guarded_polish/DESIGN.md) | [v008_guarded_polish__my_optimizer__cases_all100__20261121_162103_504206_seed20261011](versions/v008_guarded_polish/runs/v008_guarded_polish__my_optimizer__cases_all100__20261121_162103_504206_seed20261011/summary.json) | 全部100例 | 20261011 | 2 | 通过 | 100/100 | 1.067816 | 54.018 | 457ae680c527 |

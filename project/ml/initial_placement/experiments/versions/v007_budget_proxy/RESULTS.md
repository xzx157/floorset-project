# v007 公开验收回退记录

源码/权重/校准/预算冻结后完成一次公开 100 例，全部硬合法且非负，保存坐标后官方重评分一致。**Alpha 历史官方时间参考估分 0.7913595331，仍高于 v005 的 0.7794858204，因此未替换当前最佳。**

| 指标 | v007 |
|---|---:|
| 官方本地 R=1 分 | 1.1205654385 |
| Alpha 历史时间参考估分 | 0.7913595331 |
| 加权线长正差 / 面积正差 | 4.944305% / 2.987651% |
| 加权软违反率 | 2.708021% |
| Boundary / Grouping / MIB 合计 | 43 / 14 / 0 |
| solve 合计 / P95 / 最慢 | 53.732414 / 1.991227 / 4.076267 秒 |
| 时间项已触底 | 92/100 |
| 若所有时间项均触底 | 0.7843958070 |

训练集 3,000 例拟合的参考线长代理，在 1,024 个内部验证例上平均相对误差约 1.40%，这些验证例未参与拟合；主 Transformer 权重未更新。但代理、几何和预算的组合未在公开集改善总分。该整体对照不足以将回退归因于单一组件。保留实验，不挑选一次更快的重跑，也不覆盖已归档代码。

预算降低了长尾，最终布局质量项仍弱于 v005。后续版本采用基线保持与参考值无关的接收判定。公开集跨版本比较存在算法选择偏差，尚无隐藏测试结论；此处只是 Alpha 固定历史时间估分，不是榜单成绩。

## 文件介绍

| 文件 | 内容 |
|---|---|
| [MODEL.json](MODEL.json) | 公开验收前冻结的神经权重、代理、源码和预算 |
| [PROXY_CALIBRATION.json](PROXY_CALIBRATION.json) | 200 例原校准及 3000 例训练得到的岭回归参数/误差 |
| [INTERNAL_EVIDENCE.json](INTERNAL_EVIDENCE.json) | 内部消融、检查及训练来源指纹 |
| [PROFILE.json](PROFILE.json) | 内部 GPU 同步阶段审计与 3.19 秒模型初始化 |
| [score_breakdown.json](alpha_reference/score_breakdown.json) | 公式项、时间和贡献分解 |
| [per_case.csv](alpha_reference/per_case.csv) | 100 例原始指标、参考、R/T、权重和贡献 |
| `runs/v007_budget_proxy__my_optimizer__cases_all100__20261121_154943_687600_seed20261011/config.json`、`summary.json`、`diagnostics.json` | 正式配置、本地结果及官方诊断 |
| 同目录 `solutions.json`、`result.json`、`rescore.json`、`run.log` | 完整坐标、评测、重评分和日志，服务器保留 |

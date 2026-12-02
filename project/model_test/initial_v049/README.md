# v049_timed_contact_repair 测评目录

本目录整理原归档版本v049_timed_contact_repair的入口、模型指纹和本轮完整测评结果。my_optimizer.py直接导入原MyOptimizer，无算法修改；必须在本仓库依赖结构下运行，不是独立打包的模型。四种方法共享同一份Transformer权重。

## 文件介绍

| 文件 | 内容 |
|---|---|
| my_optimizer.py | 原版本的等价入口别名 |
| MODEL.json | 原源码与共同权重的指纹及路径 |
| score_breakdown.json | 本轮官方本地分、Alpha参考及公式各项 |
| per_case.csv | 本轮100题逐例指标、时间和权重 |
| summary.json、diagnostics.json | 统一官方入口生成的原摘要与诊断 |
| runs/<批次>/solutions.json、result.json、rescore.json、run.log | 本地保存的坐标、完整结果、重评分与日志 |
| evaluation_config.json | 比较工具保存的命令和批次信息，非原官方config.json |

使用上一级run_comparison.py统一复现。历史异机记录与本轮复跑分开，公开验证集不用于训练或调参。

## 本轮结果

批次20261202_220206，官方本地R=1分 **1.034792038**，Alpha历史时间参考分 **0.724354427**，完整solve **57.445秒**。100/100硬合法、非负、重评分一致。全体同机比较见上一级README。

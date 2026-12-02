# v049_timed_contact_repair 测评入口

本目录的my_optimizer.py仅导入原版本MyOptimizer，正式测试通过MODEL.json指向的原入口运行，不修改源算法或复制权重。四组共享v020原checkpoint，完整依赖由批次指纹记录。

当前A100测试见[统一说明](../README.md)及本目录a100/<批次>/round_*/。根目录已有的summary.json、diagnostics.json、score_breakdown.json等是原有历史测量，不混入本次A100统计。

## 文件介绍

| 文件 | 内容 |
|---|---|
| my_optimizer.py | 原MyOptimizer的别名入口 |
| MODEL.json | 原入口及冻结源/权重指纹 |
| a100/<批次>/round_*/evaluation_config.json | 该轮原始命令及批次参数 |
| 同目录run/summary.json | 原官方完整求解摘要 |
| 同目录run/diagnostics.json | 官方逐例线长、面积和违反 |
| 同目录scores/score_breakdown.json | 完整分数公式项及时间 |
| 同目录scores/per_case.csv | 100例分数、原始指标与时间 |
| 同目录run/solutions.json、result.json、rescore.json、run.log | 原始坐标、结果及重评分，服务器保留，不提交Git |
| 根目录evaluation_config.json、summary.json、diagnostics.json、score_breakdown.json、per_case.csv | 历史测量档案 |
| 根目录runs/、scores/ | 历史原始输出，仅本地保留 |

# 传统实验目录

这里保存 GroupFlow 的现用求解器和完整公开验证集的结果。

## 文件介绍

| 文件 | 用途 |
|---|---|
| [INDEX.md](INDEX.md) | 列出用例数、可行率、成本、用时和摘要入口 |
| [versions/v002_groupflow/DESIGN.md](versions/v002_groupflow/DESIGN.md) | 说明摆放规则、约束处理和已知局限 |
| [versions/v002_groupflow/my_optimizer.py](versions/v002_groupflow/my_optimizer.py) | GroupFlow 的可执行求解器 |
| [versions/v003_groupflow_sizing/DESIGN.md](versions/v003_groupflow_sizing/DESIGN.md) | 固定拓扑低温尺寸搜索与评测命令 |
| [versions/v003_groupflow_sizing/my_optimizer.py](versions/v003_groupflow_sizing/my_optimizer.py) | GroupFlow 加固定拓扑尺寸优化的可执行入口 |
| [config.json](versions/v002_groupflow/runs/v002_groupflow__my_optimizer__cases_all100__20261121_025014_148377_seed20261011/config.json) | 运行参数、数据及代码指纹 |
| [summary.json](versions/v002_groupflow/runs/v002_groupflow__my_optimizer__cases_all100__20261121_025014_148377_seed20261011/summary.json) | 流程状态及逐例可行性、成本和耗时 |
| [diagnostics.json](versions/v002_groupflow/runs/v002_groupflow__my_optimizer__cases_all100__20261121_025014_148377_seed20261011/diagnostics.json) | 逐例的线长、面积和约束违反诊断 |

各次归档的完整输出保存在同一版本的本地 `runs/<运行名>/`。

| 文件 | 用途 |
|---|---|
| `solutions.json` | 按官方格式保存的矩形坐标 |
| `result.json` | 官方评测器的完整结果 |
| `rescore.json` | 从保存的坐标重新计算的官方分数 |
| `run.log` | 求解与评测的终端日志 |

评测命令见[传统方法](../README.md)。参数与版本归档规则见[共用指南](../../GUIDE.md)。

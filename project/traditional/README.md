# 传统方法

当前使用 GroupFlow（`v002_groupflow`）作为机器学习路线的传统对照。它把有分组约束的模块组成小岛，用模块连线和固定引脚估计摆放位置，再通过扫描线寻找合法的空位。

完整公开验证覆盖 100 个用例，100 个布局全部可行，加权成本为 3.810435。运行条件和逐例指标见[实验索引](experiments/INDEX.md)。

尺寸搜索变体 `v003_groupflow_sizing` 从 GroupFlow 原拓扑出发做近零温宽高搜索和位置 LP。[设计与运行命令](experiments/versions/v003_groupflow_sizing/DESIGN.md)

## 文件介绍

| 文件 | 用途 |
|---|---|
| [experiments/README.md](experiments/README.md) | 说明版本目录和评测产物 |
| [experiments/INDEX.md](experiments/INDEX.md) | 查看 GroupFlow 的评测索引 |
| [my_optimizer.py](experiments/versions/v002_groupflow/my_optimizer.py) | GroupFlow 的官方接口入口及布局算法 |
| [DESIGN.md](experiments/versions/v002_groupflow/DESIGN.md) | 解释模块分组、候选位置搜索、硬约束处理和结果 |
| [my_optimizer.py（固定拓扑尺寸搜索）](experiments/versions/v003_groupflow_sizing/my_optimizer.py) | 从 GroupFlow 初值做宽高搜索和位置优化的官方入口 |
| [config.json](experiments/versions/v002_groupflow/runs/v002_groupflow__my_optimizer__cases_all100__20261121_025014_148377_seed20261011/config.json) | 记录完整评测的参数、数据和代码指纹 |
| [summary.json](experiments/versions/v002_groupflow/runs/v002_groupflow__my_optimizer__cases_all100__20261121_025014_148377_seed20261011/summary.json) | 记录逐例可行性、成本和耗时 |
| [diagnostics.json](experiments/versions/v002_groupflow/runs/v002_groupflow__my_optimizer__cases_all100__20261121_025014_148377_seed20261011/diagnostics.json) | 记录逐例线长、面积和约束违反情况 |

## 运行 GroupFlow

从仓库根目录运行，评测用例 0、49、99：

```powershell
& '.\.venv\Scripts\python.exe' -B -X utf8 project/scripts/test_optimizer.py --optimizer project/traditional/experiments/versions/v002_groupflow/my_optimizer.py --case-ids 0 49 99 --require-feasible --no-snapshot
```

去掉 `--no-snapshot` 即可归档本次运行。环境、参数和输出文件说明见[共用指南](../GUIDE.md)。

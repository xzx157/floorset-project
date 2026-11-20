# 传统方法

三版传统算法已完成 100 个公开用例的评测。下表为 2026 年 10 月 11 日、相同用例与环境的归档结果。

| 版本 | 方法 | 可行例数 | 本地加权成本 |
|---|---|---:|---:|
| [v000_baseline](experiments/versions/v000_baseline/DESIGN.md) | 官方 B*-tree + 模拟退火模板 | 0/100 | 10.000 |
| [v001_maxrects](experiments/versions/v001_maxrects/DESIGN.md) | 适配固定和预放置硬约束的 MaxRects | 100/100 | 9.122 |
| [v002_groupflow](experiments/versions/v002_groupflow/DESIGN.md) | 分组组岛、连线引导和扫描线放置 | 100/100 | 3.823 |

v000 每例触发固定尺寸或预放置硬约束罚分。v002 相对 v001 的成本下降约 58.1%，三个软约束累计违反数都减少，全部用例的外接框面积增大。各版本采用自己的搜索预算。逐次评测见[传统实验索引](experiments/INDEX.md)，早期报告存放于 [reports/](reports/)。

## 文件介绍

| 文件 | 用途 |
|---|---|
| [experiments/README.md](experiments/README.md) | 各实验版本与归档文件的导航 |
| [v000 的 my_optimizer.py](experiments/versions/v000_baseline/my_optimizer.py) | 官方 B*-tree 和模拟退火模板的实验副本 |
| [v001 的 my_optimizer.py](experiments/versions/v001_maxrects/my_optimizer.py) | MaxRects 空位搜索及固定块处理 |
| [v002 的 my_optimizer.py](experiments/versions/v002_groupflow/my_optimizer.py) | GroupFlow 分组、连线引导和扫描线放置 |
| [reports/BASELINE_SMOKE_20261011.md](reports/BASELINE_SMOKE_20261011.md) | 早期官方模板的基本评测记录 |

## 运行 GroupFlow

从仓库根目录运行，评测用例 0、49、99：

```powershell
& '.\.venv\Scripts\python.exe' -B -X utf8 project/scripts/test_optimizer.py --optimizer project/traditional/experiments/versions/v002_groupflow/my_optimizer.py --case-ids 0 49 99 --require-feasible --no-snapshot
```

去掉 `--no-snapshot` 即可归档本次运行。环境、参数和输出文件说明见[共用指南](../GUIDE.md)。

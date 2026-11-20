# FloorSet 芯片布局规划

本项目基于 Intel FloorSet 的 ICCAD 2026 Problem C，研究如何利用学习模型安排带约束的芯片模块。求解器从面积、连线、引脚与放置约束出发，生成合法矩形布局，并以线长、外接面积和软约束满足情况衡量质量。

项目采用两阶段设计。初始布局网络预测模块位置，由几何程序完成合法化。布局改进网络根据实际布局为局部变异排序。传统方法作为实验对照。

| 模块 | 当前进度 |
|---|---|
| [初始布局网络](ml/initial_placement/README.md) | `v000_graph` 已用 32 个官方训练布局完成 CPU 训练，公开验证的 21、70、120 模块三例全部可行 |
| [布局改进网络](ml/layout_refinement/README.md) | 已提供模型定义、训练数据契约和独立训练入口，候选数据生成和联合求解待实现 |
| [传统方法](traditional/README.md) | GroupFlow 与 MaxRects 均完成 100 个公开用例评测 |

## 文件介绍

```text
project/
├── ml/
│   ├── initial_placement/    初始布局网络、训练与可评测求解器
│   └── layout_refinement/    候选动作打分模型与训练入口
├── traditional/             传统算法与对照实验
├── scripts/                 共用评测与归档工具
├── tests/                   项目回归测试
└── docs/                    CPU 依赖快照与目录迁移记录
```

| 文件 | 用途 |
|---|---|
| [GUIDE.md](GUIDE.md) | 搭建 CPU 环境，查阅官方求解接口、用例参数和评测输出 |
| [ml/README.md](ml/README.md) | 说明两个网络的分工，以及合法布局如何从第一阶段传入第二阶段 |
| [traditional/README.md](traditional/README.md) | 说明传统算法、对照结果及 GroupFlow 的运行方式 |
| [scripts/test_optimizer.py](scripts/test_optimizer.py) | 加载指定版本，调用官方评测器并保存结果 |
| [scripts/experiment_store.py](scripts/experiment_store.py) | 检查算法和权重指纹，维护实验归档及索引 |

仓库根目录的 [iccad2026contest/](../iccad2026contest/) 提供官方说明、模板和评测器，[LiteTensorDataTest/](../LiteTensorDataTest/) 提供公开验证集。项目代码和项目文档位于 `project/`。

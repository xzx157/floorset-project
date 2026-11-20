# FloorSet 芯片布局规划

本项目基于 Intel FloorSet 的 ICCAD 2026 Problem C，研究如何利用学习模型安排带约束的芯片模块。求解器从面积、连线、引脚与放置约束出发，生成合法矩形布局，并以线长、外接面积和软约束满足情况衡量质量。

项目采用两阶段设计。初始布局网络预测模块位置，由几何程序完成合法化。布局改进网络根据实际布局为局部变异排序。传统方法作为实验对照。

| 模块 | 当前进度 |
|---|---|
| [初始布局网络](ml/initial_placement/README.md) | `v000_graph` 已用 32 个官方训练布局完成 CPU 训练，公开验证的 21、70、120 模块三例全部可行 |
| [布局改进网络](ml/layout_refinement/README.md) | 已提供模型定义、训练数据契约和独立训练入口，候选数据生成和联合求解待实现 |
| [传统方法](traditional/README.md) | GroupFlow 与 MaxRects 均完成 100 个公开用例评测 |

```text
floorset-project/
├── iccad2026contest/    官方比赛代码、模板和评测器
├── LiteTensorDataTest/   官方公开验证集
└── project/                     项目实现
    ├── ml/
    │   ├── initial_placement/    初始布局训练与可评测求解器
    │   └── layout_refinement/    候选动作打分模型与训练入口
    ├── traditional/             传统算法与对照实验
    ├── scripts/                 共用评测入口与实验归档
    └── tests/                   项目回归测试
```

环境安装与官方求解接口见[复现指南](GUIDE.md)。两阶段之间的数据接口见[求解器设计](ml/README.md)。

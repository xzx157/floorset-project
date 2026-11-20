# FloorSet 芯片布局规划

本项目基于 Intel FloorSet 的 ICCAD 2026 Problem C，研究如何利用学习模型安排带约束的芯片模块。求解器从面积、连线、引脚与放置约束出发，生成合法矩形布局，并以线长、外接面积和软约束满足情况衡量质量。

机器学习路线有两个独立阶段。第一阶段接收官方约束，经过预测和合法化输出初始布局。第二阶段接收初始布局，在自己的目录中负责布局改进及合法性处理。传统方法作为实验对照。

| 模块 | 当前进度 |
|---|---|
| [初始布局网络](ml/initial_placement/README.md) | `v001_graph` 已用 32 个官方训练布局完成 CPU 训练，公开验证的 21、70、120 模块三例全部可行 |
| [布局改进网络](ml/layout_refinement/README.md) | 布局改进和合法性处理由第二阶段负责人实现，当前求解只运行第一阶段 |
| [传统方法](traditional/README.md) | GroupFlow 作为传统对照，100 个公开验证用例全部可行 |

## 文件介绍

```text
project/
├── README.md                       项目入口、进度和文件导航
├── GUIDE.md                        CPU 环境、官方接口与评测命令
├── AGENTS.md                       代码组织、评测和归档约定
├── .gitattributes                  保留已评测求解器的原始字节
├── .gitignore                      排除本地数据、模型和完整评测输出
├── docs/
│   └── environment-windows-cpu.txt  Windows CPU 环境的依赖清单
├── scripts/
│   ├── test_optimizer.py           运行官方评测、复评分并重建实验索引
│   └── experiment_store.py         校验算法与权重指纹，维护归档和索引
├── tests/
│   ├── test_experiment_store.py    检查版本保护、路径和归档规则
│   └── test_groupflow.py           检查传统求解器的固定约束、分组和可复现性
├── ml/
│   ├── README.md                   两阶段接口和当前进度
│   ├── initial_placement/
│   │   ├── README.md               训练、合法化与官方评测的复现说明
│   │   ├── fetch_training_sample.py 下载并校验原始训练分片
│   │   ├── train.py                用参考模块中心训练图网络
│   │   └── experiments/
│   │       ├── INDEX.md            初始布局实验索引
│   │       └── versions/v001_graph/
│   │           ├── DESIGN.md        输入编码、网络和几何放置的设计
│   │           ├── input.py         处理官方约束并构造图特征
│   │           ├── model.py         图神经网络与模块中心预测
│   │           ├── output.py        还原坐标尺度，生成官方格式的放置输出
│   │           ├── legalize.py      扫描线摆放与硬约束处理
│   │           ├── my_optimizer.py  官方入口，串联第一阶段流程
│   │           └── runs/v001_graph__my_optimizer__cases_0-49-99__20261121_001557_673554_seed20261011/
│   │               ├── config.json      三例评测的参数及代码、权重指纹
│   │               ├── summary.json     三例的可行性、成本和耗时
│   │               └── diagnostics.json 三例的线长、面积和约束统计
│   └── layout_refinement/
│       ├── README.md               候选数据格式和独立训练用法
│       ├── model.py                候选动作的九维特征和收益预测网络
│       └── train.py                检查候选数据并训练收益预测网络
└── traditional/
    ├── README.md                   GroupFlow 对照的评测命令和结果
    └── experiments/
        ├── README.md               解释 GroupFlow 评测归档中的各个文件
        ├── INDEX.md                传统对照实验索引
        └── versions/v002_groupflow/
            ├── DESIGN.md            分组、连线引导和扫描线算法说明
            ├── my_optimizer.py      GroupFlow 的官方求解入口和实现
            └── runs/v002_groupflow__my_optimizer__cases_all100__20261011_184206_095828_seed20261011/
                ├── config.json      100 例评测的参数和指纹
                ├── summary.json     100 例的可行性、成本和耗时
                └── diagnostics.json 100 例的线长、面积和约束统计
```

本地训练数据、权重和完整评测文件见[初始布局网络](ml/initial_placement/README.md)、[布局改进网络](ml/layout_refinement/README.md)和[传统实验目录](traditional/experiments/README.md)。

仓库根目录的 [iccad2026contest/](../iccad2026contest/) 提供官方说明、模板和评测器，[LiteTensorDataTest/](../LiteTensorDataTest/) 提供公开验证集。项目代码和项目文档位于 `project/`。

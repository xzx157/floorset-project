# 两阶段学习求解器

该方法面向 ICCAD 2026 FloorSet Problem C。第一阶段根据网表与约束预测模块位置，几何合法化生成实际布局。第二阶段读取该布局，评估局部修改的潜在收益。

```text
官方输入 → 初始布局网络 → 几何合法化 → 合法矩形布局
                                          ↓
                        生成变异 → 改进网络排序 → 试放和检查
                                          ↑             │
                                          └── 更新布局 ──┘
```

| 阶段 | 训练输入和目标 | 实现状态 |
|---|---|---|
| [初始布局](initial_placement/README.md) | 原始 FloorSet-Lite 样例，以参考模块中心为监督目标 | CPU 基线已训练，公开验证用例 0、49、99 均可行 |
| [布局改进](layout_refinement/README.md) | 当前合法布局的候选动作特征，以执行动作后的成本变化为目标 | 已提供模型、数据契约和独立训练入口，候选数据生成与求解器集成待实现 |

两阶段分别训练和保存权重。未来的集成接口传递按原模块编号排列的 `N×4` 矩形坐标 `(x,y,w,h)` 和官方求解输入。训练候选由第一阶段的实际合法化结果产生。推理时由几何程序生成和执行动作，再检查布局是否可行。正式评测由完整求解器的 `MyOptimizer.solve()` 返回矩形后执行。

## 文件介绍

### 初始布局

| 文件 | 用途 |
|---|---|
| [initial_placement/README.md](initial_placement/README.md) | CPU 训练与官方评测操作说明，列出本地权重和训练数据 |
| [initial_placement/fetch_training_sample.py](initial_placement/fetch_training_sample.py) | 获取并校验官方原始分片 |
| [initial_placement/train.py](initial_placement/train.py) | 以参考模块中心为目标训练图网络 |
| [experiments/INDEX.md](initial_placement/experiments/INDEX.md) | 初始布局的评测索引 |
| [v000_graph/DESIGN.md](initial_placement/experiments/versions/v000_graph/DESIGN.md) | 输入编码、中心预测和合法化说明 |
| [v000_graph/my_optimizer.py](initial_placement/experiments/versions/v000_graph/my_optimizer.py) | 输入编码、图网络、扫描线合法化和官方 `solve()` 入口 |
| [config.json](initial_placement/experiments/versions/v000_graph/runs/v000_graph__my_optimizer__cases_0-49-99__20261120_192937_423172_seed20261011/config.json) | 三用例评测参数及代码、权重指纹 |
| [summary.json](initial_placement/experiments/versions/v000_graph/runs/v000_graph__my_optimizer__cases_0-49-99__20261120_192937_423172_seed20261011/summary.json) | 三例的可行性、成本和耗时 |
| [diagnostics.json](initial_placement/experiments/versions/v000_graph/runs/v000_graph__my_optimizer__cases_0-49-99__20261120_192937_423172_seed20261011/diagnostics.json) | 三例的线长、面积及约束违反情况 |

### 布局改进

| 文件 | 用途 |
|---|---|
| [layout_refinement/README.md](layout_refinement/README.md) | 候选数据契约、训练命令和权重说明 |
| [layout_refinement/model.py](layout_refinement/model.py) | 候选特征顺序和收益预测网络 |
| [layout_refinement/train.py](layout_refinement/train.py) | 校验候选数据并训练第二阶段权重 |

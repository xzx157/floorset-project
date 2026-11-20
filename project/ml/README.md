# 两阶段学习求解器

第一阶段 `initial_placement/` 从官方约束生成合法初始布局。第二阶段 `layout_refinement/` 从初始放置出发改进布局，在自己的目录内负责改进网络和合法性处理。

```text
initial_placement/  官方约束 → 输入编码 → 中心预测 → 解码与合法化 → 初始放置
                                                                       ↓
layout_refinement/  原约束 + 初始放置 → 改进网络与合法性处理 → 改进后的放置
```

| 阶段 | 训练输入和目标 | 实现状态 |
|---|---|---|
| [初始布局](initial_placement/README.md) | 原始 FloorSet-Lite 样例，以参考模块中心为监督目标 | CPU 基线已训练，公开验证用例 0、49、99 均可行 |
| [布局改进](layout_refinement/README.md) | 训练方案由第二阶段负责人维护 | 当前评测只运行第一阶段 |

第一阶段通过 `MyOptimizer.solve(...)` 接收官方求解参数，返回按原模块编号排列的 `list[tuple[float, float, float, float]]`，每个元组是 `(x, y, w, h)`。接入第二阶段时，调用方可将原约束和这份初始放置一同交给第二阶段。当前官方评测直接使用第一阶段返回的布局。

## 文件介绍

### 初始布局

| 文件 | 用途 |
|---|---|
| [initial_placement/README.md](initial_placement/README.md) | CPU 训练与官方评测操作说明，列出本地权重和训练数据 |
| [initial_placement/fetch_training_sample.py](initial_placement/fetch_training_sample.py) | 获取并校验官方原始分片 |
| [initial_placement/train.py](initial_placement/train.py) | 以参考模块中心为目标训练图网络 |
| [experiments/INDEX.md](initial_placement/experiments/INDEX.md) | 初始布局的评测索引 |
| [v001_graph/DESIGN.md](initial_placement/experiments/versions/v001_graph/DESIGN.md) | 输入编码、中心预测和合法化说明 |
| [v001_graph/input.py](initial_placement/experiments/versions/v001_graph/input.py) | 读取官方约束并编码图输入 |
| [v001_graph/model.py](initial_placement/experiments/versions/v001_graph/model.py) | 图神经网络预测归一化模块中心 |
| [v001_graph/output.py](initial_placement/experiments/versions/v001_graph/output.py) | 还原中心坐标，调用合法化并返回布局 |
| [v001_graph/legalize.py](initial_placement/experiments/versions/v001_graph/legalize.py) | 扫描空位，处理固定尺寸、预放置和重叠 |
| [v001_graph/my_optimizer.py](initial_placement/experiments/versions/v001_graph/my_optimizer.py) | 官方 `solve()` 入口，串联第一阶段 |
| [config.json](initial_placement/experiments/versions/v001_graph/runs/v001_graph__my_optimizer__cases_0-49-99__20261121_001557_673554_seed20261011/config.json) | 三用例评测参数及代码、权重指纹 |
| [summary.json](initial_placement/experiments/versions/v001_graph/runs/v001_graph__my_optimizer__cases_0-49-99__20261121_001557_673554_seed20261011/summary.json) | 三例的可行性、成本和耗时 |
| [diagnostics.json](initial_placement/experiments/versions/v001_graph/runs/v001_graph__my_optimizer__cases_0-49-99__20261121_001557_673554_seed20261011/diagnostics.json) | 三例的线长、面积及约束违反情况 |

### 布局改进

| 文件 | 用途 |
|---|---|
| [layout_refinement/README.md](layout_refinement/README.md) | 候选数据契约、训练命令和权重说明 |
| [layout_refinement/model.py](layout_refinement/model.py) | 候选特征顺序和收益预测网络 |
| [layout_refinement/train.py](layout_refinement/train.py) | 校验候选数据并训练第二阶段权重 |

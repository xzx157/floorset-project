# v160 的两阶段求解流程

[求解器](initial_placement/experiments/versions/v160_ecbl_room_q/my_optimizer.py) 对每个实例调用一次关系 Transformer。网络预测全局布局，几何算法将预测修正为可行矩形。第二阶段用拟合的线性 Q 函数决定先验证哪些局部动作，整个过程中不再运行 Transformer。

| 环节 | 输入 | 输出 |
|---|---|---|
| [初始布局](initial_placement/README.md) | 目标面积、连线、引脚、放置约束和允许使用的几何 | 按原编号排列的合法矩形及软约束统计 |
| [布局改进](layout_refinement/README.md) | 同一问题、合法矩形和剩余违反 | 通过验收的新布局，或原合法布局 |

例如，某组模块需要相互接触。第一阶段用组关系和接触预测确定优先连接的模块，再尝试让这些矩形共边。如果组内仍有多个连通分量，第二阶段就在分量之间寻找可用空白或可交换的模块。每个动作都根据实际矩形重新检查。

## 文件介绍

| 文件 | 用途 |
|---|---|
| [SELECTED.json](initial_placement/SELECTED.json) | v160 入口、权重和公开验证摘要 |
| [my_optimizer.py](initial_placement/experiments/versions/v160_ecbl_room_q/my_optimizer.py) | 组装两阶段，执行有条件的局部搜索 |
| [CHECKPOINTS.json](initial_placement/experiments/versions/v160_ecbl_room_q/CHECKPOINTS.json) | `stage_one` 和 `stage_two` 的相对路径 |
| [input.py](initial_placement/experiments/versions/v020_refined_reference/input.py) | 将允许的几何、连线和约束编码为张量 |
| [model.py](initial_placement/experiments/versions/v020_refined_reference/model.py) | 关系 Transformer |
| [output.py](initial_placement/experiments/versions/v020_refined_reference/output.py) | 还原矩形并应用固定几何 |
| [geometry.py](layout_refinement/geometry.py) | 问题输入、硬约束复核和软违反统计 |
| [rooms.py](layout_refinement/experiments/versions/v067_ecbl_room_q/rooms.py) | 房间动作、局部形状与偏移 |
| [policy.py](layout_refinement/experiments/versions/v067_ecbl_room_q/policy.py) | 动作价值函数与权重读取 |
| [search.py](layout_refinement/experiments/versions/v067_ecbl_room_q/search.py) | 探测、验收、停止和回退 |
| [RL_HANDOFF_V2.md](../docs/RL_HANDOFF_V2.md) | 初始布局、房间与模块尺寸的交接 |
| [RL_SEARCH_V3.md](../docs/RL_SEARCH_V3.md) | 动作状态、停止条件和诊断字段 |
| [TRANSFORMER_TRAINING.md](../docs/TRANSFORMER_TRAINING.md) | 两阶段的学习目标与权重来源 |

文件路径中的数字是依赖模块的目录标识。运行时只需按[运行指南](../GUIDE.md)指定 v160 的 `my_optimizer.py`，无需分别启动两个阶段。

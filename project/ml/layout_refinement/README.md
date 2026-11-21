# 布局改进网络

布局改进网络为已有合法布局的候选动作预测成本降低量。当前提供轻量 MLP 和独立 CPU 训练入口。后续将加入候选生成、离线打分与多轮求解。

RL 搜索开发遵循[初始布局与 RL 搜索交接协议 v1](../../docs/RL_HANDOFF.md)，包括 `refine`、内层几何求解、硬检查、奖励、预算和回退。现有 MLP 及本页的九维数据接口作为候选收益回归基线保留；RL 轨迹采用独立带版本的数据格式。

## 文件介绍

| 文件 | 职责 |
|---|---|
| [RL_HANDOFF.md](../../docs/RL_HANDOFF.md) | 第一阶段与本阶段的共享交接协议及待实现接口 |
| [model.py](model.py) | 固定特征顺序，逐候选输出一个预期收益 |
| [train.py](train.py) | 验证候选数据，用 Smooth L1 拟合收益，保存独立权重 |
| `data/train_candidates.pt` | 候选生成器的预定输出，包含特征和离线收益标签 |
| `checkpoints/model.pt` | 训练生成的本地权重，附带特征顺序和数据指纹 |

## 数据接口

后续的数据生成器从第一阶段输出的合法布局出发，生成并离线评估单块平移、连通分量整体平移和同组贴边动作。第一轮可以只收集前两类。按原始布局划分数据，同一题的动作与多轮状态使用同一数据划分。每个训练文件为一个 PyTorch 字典，约定如下。

| 字段 | 内容 |
|---|---|
| `feature_names` | 字符串列表，顺序与 `model.FEATURE_NAMES` 一致 |
| `features` | 浮点张量 `[候选数, 9]`，每行对应一个动作 |
| `gains` | 浮点张量 `[候选数]`，当前布局成本减去候选布局成本。数值越大，改进越大 |

特征包含三类动作的独热标记、横纵位移除以总目标面积的平方根、移动模块数占比、移动面积占比、受影响连线权重占比，以及移动模块是否接触当前外接框。第一版收集合法候选，包括收益为负或为零的动作。硬约束检查与布局落位由候选生成和执行层负责。

## 独立训练

生成训练数据后，从仓库根目录运行。输出默认保存为本目录的 `checkpoints/model.pt`。

```powershell
$python = '.\.venv\Scripts\python.exe'
$data = 'project/ml/layout_refinement/data/train_candidates.pt'
& $python -B -X utf8 project/ml/layout_refinement/train.py --data $data --check-data
& $python -B -X utf8 project/ml/layout_refinement/train.py --data $data
```

`--check-data` 只验证文件结构并执行前向计算。权重记录特征顺序、训练数据指纹与每轮损失。

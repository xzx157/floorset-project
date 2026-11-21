# 布局改进网络

本阶段提供候选收益回归基线，以及供外层 RL 调用的固定拓扑几何优化后端。几何后端使用 LP 优化位置，以确定性 z 候选调整自由模块尺寸；RL 环境、策略训练和正式两阶段求解器尚未接入。

RL 搜索开发遵循[初始布局与 RL 搜索交接协议 v1](../../docs/RL_HANDOFF.md)，包括 `refine`、内层几何求解、硬检查、奖励、预算和回退。现有 MLP 及本页的九维数据接口作为候选收益回归基线保留；RL 轨迹采用独立带版本的数据格式。

## 文件介绍

| 文件 | 职责 |
|---|---|
| [RL_HANDOFF.md](../../docs/RL_HANDOFF.md) | 第一阶段与本阶段的共享交接协议及待实现接口 |
| [geometry.py](geometry.py) | 几何优化、输入类型、拓扑提取和实际硬软检查的公共入口 |
| [requirements-geometry.txt](requirements-geometry.txt) | 独立几何后端和合成检查的固定依赖，不包含 PyTorch |
| [DESIGN.md](experiments/versions/v001_lp_geometry/DESIGN.md) | LP、面积 z 参数、固定代理目标、预算与局限 |
| [contracts.py](experiments/versions/v001_lp_geometry/contracts.py) | 官方输入适配、掩码、配置及结果类型 |
| [topology.py](experiments/versions/v001_lp_geometry/topology.py) | 分离 DAG 的提取、传递约简及非重叠覆盖验证 |
| [checks.py](experiments/versions/v001_lp_geometry/checks.py) | 实际矩形硬检查与 Boundary/Grouping/MIB 统计 |
| [objective.py](experiments/versions/v001_lp_geometry/objective.py) | 固定的输入可得代理目标，供几何与 RL 共用 |
| [geometry.py（v001）](experiments/versions/v001_lp_geometry/geometry.py) | 限时两线程位置 LP、自由尺寸候选及结果筛选 |
| [validate.py](experiments/versions/v001_lp_geometry/validate.py) | 运行合成测试及 21/70/120 模块合成检查，记录环境和源码指纹 |
| [VALIDATION.json](experiments/versions/v001_lp_geometry/VALIDATION.json) | 30 项合成测试及三个合成规模的实测摘要，不是官方分数 |
| [test_rl_geometry.py](../../tests/test_rl_geometry.py) | 解析最优、锚点冲突、尺寸搜索、软约束和超时等合成检查 |
| [model.py](model.py) | 固定特征顺序，逐候选输出一个预期收益 |
| [train.py](train.py) | 验证候选数据，用 Smooth L1 拟合收益，保存独立权重 |
| `data/train_candidates.pt` | 候选生成器的预定输出，包含特征和离线收益标签 |
| `checkpoints/model.pt` | 训练生成的本地权重，附带特征顺序和数据指纹 |

## 几何优化调用

从仓库根目录使用独立 Python 3.10 环境；当前课程第一阶段清单中的 SciPy 1.8 不支持透传线程限制，本组件单独固定 NumPy 1.23.5 与 SciPy 1.11.4。不会修改第一阶段依赖清单。

```powershell
python -m venv project/.venv
& .\project\.venv\Scripts\python.exe -m pip install -r project/ml/layout_refinement/requirements-geometry.txt
& .\project\.venv\Scripts\python.exe -B -X utf8 -m unittest project.tests.test_rl_geometry -v
```

下面是可直接执行的最小示例。实际集成时，将第一阶段输出作为 `initial`，将官方 `solve` 的七个参数交给 `ProblemInput.from_solve`。

```python
import numpy as np
from project.ml.layout_refinement.geometry import (
    ProblemInput, extract_topology, optimize_geometry,
)

initial = np.array([[0., 0., 1., 1.], [4., 0., 1., 1.]])
problem = ProblemInput.from_solve(
    2, [1., 1.], [[0, 1, 1.]], [], [], np.zeros((2, 5)), None,
)
topology = extract_topology(initial)
result = optimize_geometry(problem, topology, initial, max_seconds=1.0, seed=0)
# 失败时保留外层当前状态；不能接收不满足候选拓扑的旧布局。
layout = result.layout if result.status == "ok" else initial.copy()
print(result.status, result.cost, layout.tolist())
```

`topology` 接受 `SeparationTopology` 或协议中的字典；传 `None` 时从初值提取。`GeometryConfig(max_shape_trials=0)` 仅优化位置，默认最多八次尺寸候选 LP。预放置坐标和固定宽高始终恢复输入值。超时、不可行和错误返回 `layout=None`，并在 `diagnostics` 中给出原因、实际耗时及调用数。

成功结果包含 `cost`、`objective_id` 和 `soft_violations`。外层奖励用同一个 `InputObjective(problem)` 比较旧、新实际布局。软计数只需 `evaluate_soft_constraints(problem, layout)`，不读取标签。LP 的软间隙与面积线性化只负责提出候选，接收依据是真实违反率和固定代理成本。

本后端按分离 DAG 保持模块相对次序；完整 CBL room 编解码和包含关系尚未实现。尺寸是有限搜索，不能宣称几何全局最优；当前测试是合成验证，尚未进行正式公开样例的质量验收。

本次 30 项合成测试全部通过；21/70/120 模块合成检查均硬合法、代理成本不增加，函数耗时约 0.067/0.322/0.787 秒。结果和源码指纹见 `VALIDATION.json`。复现并保存新记录时使用 `python -B -m project.ml.layout_refinement.experiments.versions.v001_lp_geometry.validate --output project/ml/layout_refinement/experiments/versions/v001_lp_geometry/runs/<新运行>/validation.json`，输出文件已存在时拒绝覆盖。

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

# 布局改进网络

本阶段提供候选收益回归基线，以及供外层 RL 调用的固定 room 位置 LP。上游先给定模块尺寸并解码确定 rooms；LP 只优化 block 在所属 room 内的偏移。room、外框和模块尺寸均不作为变量，也没有面积目标或内部 z 搜索。RL 环境、CBL 编解码和正式两阶段求解器尚未接入。

RL 搜索开发遵循[交接协议 v2](../../docs/RL_HANDOFF_V2.md)，包括已解码 rooms、内层位置 LP、硬检查、奖励、预算和回退。现有 MLP 及本页的九维数据接口作为候选收益回归基线保留；RL 轨迹采用独立带版本的数据格式。

## 文件介绍

| 文件 | 职责 |
|---|---|
| [RL_HANDOFF_V2.md](../../docs/RL_HANDOFF_V2.md) | 当前固定 room 接口、原始输入及预算/回退约定 |
| [RL_HANDOFF.md](../../docs/RL_HANDOFF.md) | 保留 v1 的分离 DAG 历史方案 |
| [geometry.py](geometry.py) | 当前 v002 公共入口，导出 FixedRooms 和固定 room 位置 LP |
| [requirements-geometry.txt](requirements-geometry.txt) | 独立几何后端和合成检查的固定依赖，不包含 PyTorch |
| [DESIGN.md（v002）](experiments/versions/v002_fixed_rooms/DESIGN.md) | 固定 room 内的偏移 LP、硬检查和实际评价 |
| [rooms.py](experiments/versions/v002_fixed_rooms/rooms.py) | 只读 room 分区、block→room 映射、给定尺寸和指纹 |
| [checks.py（v002）](experiments/versions/v002_fixed_rooms/checks.py) | 原硬约束、给定尺寸和 room 内包含关系复核 |
| [geometry.py（v002）](experiments/versions/v002_fixed_rooms/geometry.py) | 一次限时位置 LP，不改变 room 或尺寸 |
| [validate.py（v002）](experiments/versions/v002_fixed_rooms/validate.py) | 新模型及历史回归检查、固定 room 合成运行和指纹 |
| [VALIDATION.json（v002）](experiments/versions/v002_fixed_rooms/VALIDATION.json) | 53 项检查和三个合成规模的实测摘要 |
| [test_fixed_rooms.py](../../tests/test_fixed_rooms.py) | 固定 room/尺寸、空 room、越界、软计数和 LP 目标回归 |
| [DESIGN.md（v001）](experiments/versions/v001_lp_geometry/DESIGN.md) | 历史可变外框与 z 搜索模型，已由 v002 替代 |
| [contracts.py](experiments/versions/v001_lp_geometry/contracts.py) | 官方输入适配、掩码、配置及结果类型 |
| [topology.py](experiments/versions/v001_lp_geometry/topology.py) | 分离 DAG 的提取、传递约简及非重叠覆盖验证 |
| [checks.py](experiments/versions/v001_lp_geometry/checks.py) | 实际矩形硬检查与 Boundary/Grouping/MIB 统计 |
| [objective.py](experiments/versions/v001_lp_geometry/objective.py) | 固定的输入可得代理目标，供几何与 RL 共用 |
| [geometry.py（v001）](experiments/versions/v001_lp_geometry/geometry.py) | 历史几何算法；v002 仅复用其通用稀疏 LP 求解包装 |
| [validate.py](experiments/versions/v001_lp_geometry/validate.py) | 运行合成测试及 21/70/120 模块合成检查，记录环境和源码指纹 |
| [VALIDATION.json](experiments/versions/v001_lp_geometry/VALIDATION.json) | 30 项合成测试及三个合成规模的实测摘要，不是官方分数 |
| [test_rl_geometry.py](../../tests/test_rl_geometry.py) | 显式导入 v001 的历史 30 项回归，测试逻辑不变 |
| [model.py](model.py) | 固定特征顺序，逐候选输出一个预期收益 |
| [train.py](train.py) | 验证候选数据，用 Smooth L1 拟合收益，保存独立权重 |
| `data/train_candidates.pt` | 候选生成器的预定输出，包含特征和离线收益标签 |
| `checkpoints/model.pt` | 训练生成的本地权重，附带特征顺序和数据指纹 |

## 几何优化调用

从仓库根目录使用独立 Python 3.10 环境；当前课程第一阶段清单中的 SciPy 1.8 不支持透传线程限制，本组件单独固定 NumPy 1.23.5 与 SciPy 1.11.4。不会修改第一阶段依赖清单。

```powershell
python -m venv project/.venv
& .\project\.venv\Scripts\python.exe -m pip install -r project/ml/layout_refinement/requirements-geometry.txt
& .\project\.venv\Scripts\python.exe -B -X utf8 -m unittest project.tests.test_fixed_rooms project.tests.test_rl_geometry -v
```

下面是可直接执行的最小示例。实际集成时，将第一阶段输出作为 `initial`，将官方 `solve` 的七个参数交给 `ProblemInput.from_solve`；再传入上游解码的 rooms、映射和本次给定尺寸。

```python
import numpy as np
from project.ml.layout_refinement.geometry import (
    FixedRooms, ProblemInput, optimize_geometry,
)

initial = np.array([[0., 0., 1., 1.], [5., 1., 1., 1.]])
problem = ProblemInput.from_solve(
    2, [1., 1.], [[0, 1, 1.]], [], [], np.zeros((2, 5)), None,
)
rooms = FixedRooms(
    rooms=[[0., 0., 3., 2.], [3., 0., 3., 2.]],
    block_to_room=[0, 1],
    block_sizes=[[1., 1.], [1., 1.]],
)
result = optimize_geometry(problem, rooms, initial, max_seconds=1.0, seed=0)
# 失败时保留外层当前状态；不能把新 room 之外的旧布局当作执行成功。
layout = result.layout if result.status == "ok" else initial.copy()
print(result.status, result.cost, layout.tolist())
```

`rooms` 接受 `FixedRooms` 或协议中的 `fixed_rooms/v1` 字典；明确拒绝纯分离 DAG 和 `None`。Rooms 必须组成不重叠的矩形分区，空房间显式保留且不进入实际 block 输出，一个 room 最多分配一个 block。给定尺寸放不下或预放置在所属 room 外时返回不可行，不修改 room 或尺寸。

每次调用最多求解一个 LP，变量只有实际 block 的横纵偏移和线长/软间隙辅助量；没有外框、尺寸变量或面积系数。`GeometryConfig` 只配置间隙、位移和接触余量；原 `max_shape_trials` 不再适用。尺寸 z 搜索移到上游，改变尺寸后须重新解码全部 rooms。

结果 `schema_version=2`，成功时包含 `cost`、`objective_id` 和 `soft_violations`；超时、不可行和错误返回 `layout=None`。`diagnostics` 记录固定 room 指纹、固定外框、调用数和实际指标。若旧布局满足新 rooms 及尺寸，保留它作为最佳缓存候选；否则不能用它冒充本次成功结果。

软约束仍通过 `evaluate_soft_constraints(problem, layout)` 针对实际 block 统计，不读取标签。LP 的 Boundary 距离参考固定 room 外框，仅作候选引导；最终 Boundary 与面积按实际 block 外接框评价，不能用 room 外框替代。外层奖励仍用同一个 `InputObjective(problem)` 比较实际布局。

本次 v002 的 23 项新检查及 v001 的 30 项回归全部通过；21/70/120 模块固定 room 合成检查均硬合法、room/尺寸不变且代理成本不增加，函数耗时约 0.006/0.015/0.024 秒。记录见 v002 的 `VALIDATION.json`。复现使用 `python -B -m project.ml.layout_refinement.experiments.versions.v002_fixed_rooms.validate --output project/ml/layout_refinement/experiments/versions/v002_fixed_rooms/runs/<新运行>/validation.json`，已有记录不覆盖。

完整 CBL 编解码和正式两阶段求解器尚未接入；当前仅有合成验证。原 v001 的源码、旧模型和历史验证 JSON 均保留，其测试入口现已显式绑定原版本。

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

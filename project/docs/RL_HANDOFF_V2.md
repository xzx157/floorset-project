# 初始布局与 RL 搜索交接协议 v2：固定 room 位置 LP

本协议替代 [v1 的几何接口](RL_HANDOFF.md)。第一阶段的官方 `solve` 七参数和合法初值 `InitialPlacement` 不变；改变的是内层几何执行器：拓扑和模块尺寸给定后，由上游完成 room 解码，LP 只优化 block 在已确定 room 内的位置。外层 `refine`、CBL/ECBL 编解码和 RL 训练尚未实现。

## 职责与流程

第一阶段负责人继续维护 `project/ml/initial_placement/`，交付按原编号排列的合法 `(x,y,w,h)`、来源版本和权重指纹。RL 负责人维护 `project/ml/layout_refinement/`，负责拓扑/尺寸搜索、room 解码适配、位置 LP、奖励、预算和回退。

```text
第一阶段合法布局
  → 外层选拓扑和模块尺寸（例如 z）
  → 解码确定所有 rooms、block→room 映射及固定外框
  → 一次固定 room 位置 LP
  → 实际矩形硬检查、软违反和输入代理 J
  → 外层奖励、状态更新或回退
```

给定尺寸时 LP 不得扩大、移动、重新分配 room，不得改变 block 宽高，也不在内部搜索 z。外层修改拓扑或 z 后必须重新解码。仅给分离 DAG 或旧布局不足以确定 room；当前入口明确拒绝猜测。

## 官方输入

沿用 v1 的 `ProblemInput` 和 `ProblemInput.from_solve`：只接收官方允许的七个 solve 输入，保持原模块编号，处理尾部 padding 并屏蔽未知几何。自由 block 的已知几何全为 -1；仅固定形状的 block 保留宽高；预放置 block 保留完整四元组。输入复制为只读 CPU 数组，不透传标签、隐藏参考或官方评分对象。

## 已解码的 `FixedRooms`

| 字段 | 语义 |
|---|---|
| `encoding` | 字符串 `fixed_rooms/v1`，独立于整体协议的 v2 版本号 |
| `rooms` | `float64[R,4]`，每个 room 的固定 `(x,y,w,h)`，位置和尺寸都不是 LP 变量 |
| `block_to_room` | `int64[N]`，第 i 个实际 block 所属的 room 编号，必须有效且互不重复 |
| `block_sizes` | `float64[N,2]`，本次给定的实际 block 宽高，必须保持不变 |
| `frame` | 可选 `float64[4]` 固定 `(x,y,w,h)`；省略时从 rooms 推导 |

```json
{
  "encoding": "fixed_rooms/v1",
  "rooms": [[0, 0, 3, 2], [3, 0, 3, 2]],
  "block_to_room": [0, 1],
  "block_sizes": [[1, 1], [1, 1]],
  "frame": [0, 0, 6, 2]
}
```

Rooms 必须非负、有限、互不重叠并覆盖固定矩形外框。未分配 block 的 room 表示空房间，不进入实际布局输出、连线、面积目标或约束组；空 room 允许零宽或零高。每个实际 block 独占一个 room；不能把 room 编号当作 block 编号。

构造器验证分区与映射，保存独立只读副本及 SHA-256。模块能否放进所属 room、给定尺寸是否满足面积和固定几何、预放置是否在 room 内，则由执行器判定；不相容时返回不可行，不能修改 room 修补。

## 调用与结果

```python
optimize_geometry(problem: ProblemInput,
                  rooms: FixedRooms,
                  warm_start: "float64[N,4]",
                  max_seconds: float,
                  seed: int = 0,
                  *, config: GeometryConfig | None = None) -> GeometryResult
```

`rooms` 也接受上述字典。公共入口为 [geometry.py](../ml/layout_refinement/geometry.py)，实现归档在 [v002_fixed_rooms](../ml/layout_refinement/experiments/versions/v002_fixed_rooms/DESIGN.md)。旧 v001 的 `topology=`、`None` 自动提图和 `max_shape_trials` 配置不再属于当前接口；历史实现仍可显式导入原版本。

`warm_start` 必须对原始问题硬合法，允许不符合本次新 rooms 或新给定尺寸。只有同时满足当前 rooms 和给定尺寸时，旧布局才进入本次最佳缓存；否则仅作位置参考，不能作为本次成功回退结果。

`GeometryResult.schema_version=2`，保留 `status / layout / elapsed_seconds / cost / objective_id / soft_violations / diagnostics`。状态为 `ok / infeasible / timeout / error`；只有 `ok` 携带候选布局。`diagnostics` 记录固定 room 指纹、固定外框、LP 调用数、原生线程/预算及真实几何指标。调用方自身保存旧状态，失败时回退。

## 位置 LP 与检查

所属 room 为 `(X,Y,W,H)`，block 给定尺寸为 `(w,h)` 时，只求偏移 `(u,v)`：

```text
0 <= u <= W-w,  0 <= v <= H-h
x = X+u,       y = Y+v
```

预放置用固定偏移上下界实现；给定宽高不得改变。LP 目标包含精确的加权中心曼哈顿线长、到固定外框的 Boundary 距离代理、相邻 rooms 的 Grouping 接触间隙代理和微弱位移正则。没有面积项、外框变量或尺寸变量。MIB 在本次尺寸给定后保持不变，不在位置 LP 中修复。

LP 返回后，检查原始硬约束、给定尺寸不变、room 内包含和原模块编号。软违反计数继续针对实际 block：Grouping 要正长度边接触，MIB 使用实际尺寸，Boundary 使用实际 block 外接框。固定 room 外框不能替代官方实际 block 外接框；外侧 room 有余量时，后者仍可能随 block 移动改变，最终评价如实计算。

沿用固定的输入可得 `InputObjective` 和 `objective_id`，外层奖励用执行后真实矩形的 `J_current-J_candidate`；不能把 LP 连续间隙代理当作真实违反次数。若 warm start 也适用于当前 rooms，输出的代理 J 不增加；该保证不等于官方分数保证。

## 预算、数据和验收

位置 LP 每次几何调用最多求解一次，原生两线程、剩余时间限制和 `perf_counter` 计时保持。零预算返回 `timeout/layout=None`；超时、输入错误和不可行均不返回非法候选。函数计时包含自身复制、验证、构图、求解及打分；上游 room 解码和输入适配另计入第二阶段总预算。

外层 `SearchBudget`、失败尝试计数、最佳缓存和完整 solve 计时沿用 v1。每个改变尺寸后重新解码的几何调用都消耗预算，不能用 LP 外循环隐藏 z 搜索开销。

训练划分、公开验证隔离、权重冻结、模型初始化另计和 GPU 同步审计遵循 [AGENTS.md](../AGENTS.md) 与 [数据协议](DATA_PROTOCOL.md)。正式真实样例仍只用统一 `project/scripts/test_optimizer.py`，当前组件仅有合成验证；已有 v001 算法和历史记录不覆盖。九维候选收益回归模型不受本协议改变，RL 轨迹仍用独立版本格式。

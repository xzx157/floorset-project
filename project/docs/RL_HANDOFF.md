# 初始布局与 RL 搜索交接协议 v1

本文保留 v1 的分离 DAG 方案；当前几何接口已由 [v2 固定 room 协议](RL_HANDOFF_V2.md)替代。下文 v001 调用须显式导入原版本，公共 `layout_refinement/geometry.py` 已切换到固定 room LP。原方案和历史验证记录不改写为新模型。

两人以本文件约定第一阶段布局生成与第二阶段 RL 搜索的边界。第一阶段交付按原模块编号排列的合法矩形；第二阶段在预算内搜索，返回已检查的最佳布局。拓扑搜索采用“修改拓扑 → 内层几何优化 → 检查实际矩形 → 计算奖励”的顺序。

本协议在 `main` 固定，RL 开发分支为 `research/rl-search`。内层 `optimize_geometry` 和输入类型现由 [v001 几何后端](../ml/layout_refinement/README.md#几何优化调用)实现；外层 `refine` 和 RL 训练仍待实现。当前官方入口和已有监督训练程序按各自接口运行。协议不预先限定 PPO、DQN 或某一种拓扑表示。

## 分工与代码位置

| 负责人 | 交付及维护范围 |
|---|---|
| 第一阶段负责人 | `project/ml/initial_placement/`：输入编码、初始模型、解码及本阶段合法化；交付可独立调用的初始布局生成器、来源版本和匹配权重指纹 |
| RL 搜索负责人 | `project/ml/layout_refinement/`：交接适配器、状态与动作、几何执行层、奖励、训练、搜索及本阶段合法性检查；实现本文的 `refine` 和 `optimize_geometry` |
| 双方共同维护 | 本协议、输入掩码、约束口径、代理目标定义及集成版本；字段或语义改变先同步协议，破坏兼容时提升 `schema_version` |

当前第一阶段来源是 [v020_refined_reference/my_optimizer.py](../ml/initial_placement/experiments/versions/v020_refined_reference/my_optimizer.py)。适配器可调用其现有 `solve` 获得矩形，再包装成交接对象；第一阶段不必先输出 CBL 或策略网络特征。v020 已包含几何优化，这些步骤计入第一阶段成本。

已归档算法、校准和权重不覆盖。复用其几何算法时在新版本明确来源并记录指纹；新建可评测的两阶段求解器时，沿用[工作约定](../AGENTS.md)规定的版本目录和统一评测入口。

## 官方输入与内部数据

外部接口保持：

```python
solve(block_count, area_targets, b2b_connectivity, p2b_connectivity,
      pins_pos, constraints, target_positions=None) -> list[tuple[float, float, float, float]]
```

内部 `ProblemInput` 只包含这七个允许的输入，名称与含义不变。`N = block_count`，模块编号始终为 `0..N-1`，引脚编号为 `0..P-1`。

| 字段 | 形状与语义 |
|---|---|
| `block_count` | 非负整数 `N` |
| `area_targets` | `[N]`，目标面积 |
| `b2b_connectivity` | `[E,3]`，模块编号、模块编号、权重 |
| `p2b_connectivity` | `[F,3]`，引脚编号、模块编号、权重 |
| `pins_pos` | `[P,2]`，固定引脚坐标 |
| `constraints` | `[N,5]`，固定形状、预放置、MIB 组号、Grouping 组号、Boundary 位掩码 |
| `target_positions` | `[N,4]`，允许提供的已知 `(x,y,w,h)`；见下述掩码规则 |

适配器将张量或列表复制为 CPU NumPy 数组，连续值用 `float64`、约束用 `int64`。连接表保持三列结构，其编号列必须为有效整数值。空连接表、空引脚分别保持 `[0,3]`、`[0,2]`；不把 padding 当作模块，不重编号，不原地修改调用方数据。网络内部的归一化和设备转换由各阶段自行完成，交接矩形始终使用官方输入的坐标单位。

自由模块的已知几何四列必须是 `-1`；仅固定形状的模块只保留宽高，位置为 `-1`；预放置模块保留四列。两种标志同时出现时按预放置处理。`target_positions=None` 仅允许全部模块都没有固定形状或预放置标志，适配器此时生成全 `-1` 数组。所需已知几何缺失时报告输入错误，不能从标签补齐。具体口径见[官方求解接口](../GUIDE.md#官方求解接口)。

### 第一阶段输出 `InitialPlacement`

| 字段 | 约定 |
|---|---|
| `schema_version` | 整数 `1` |
| `layout` | `float64[N,4]`，第 `i` 行是实际模块 `i` 的左下角与宽高 `(x,y,w,h)` |
| `topology` | 可选，默认为 `None`；有值时使用下节的已注册格式 |
| `producer` | `version: str`、`checkpoint_sha256: str \| None`、`seed: int \| None`；无模型或无随机性时对应值为 `None` |

`layout` 必须有限、宽高为正、坐标非负，并通过本协议的硬检查。`N=0` 时为 `[0,4]`。交接层不直接透传任意训练标签、缓存、诊断对象或官方评分对象；只传上述允许字段。源码与目标配置指纹记录在实验配置中。

第一阶段返回非法布局视为交接失败，搜索不得以此启动或把它当作合法回退。缺失权重等初始化错误应明确报错，禁止静默替换成另一模型。

### 可选拓扑 `separation_dag/v1`

第一版可只交付 `layout`，由 RL 适配器确定性地提取分离关系。推荐的通用表示为两个有向无环图：

```json
{
  "encoding": "separation_dag/v1",
  "x_edges": [[0, 1]],
  "y_edges": []
}
```

`x_edges` 的 `[i,j]` 表示 `x_i + w_i <= x_j`；`y_edges` 表示 `y_i + h_i <= y_j`。两图分别无环，禁止自环、重复边及越界编号。每一对实际模块都必须在至少一轴上有一条定向路径，以保证正尺寸矩形的非重叠覆盖；可以保存满足这一条件的传递约简。拓扑有效还不保证固定位置等约束下的几何可行性，后者由内层求解和实际矩形检查决定。

从合法几何提取时，每对模块选一个成立的分离方向，多个方向可用时固定选择顺序并记录在适配器版本中；数值容差与硬检查配置一致。内层成功返回的矩形必须满足候选拓扑，不能在未更新状态的情况下偷偷改回另一拓扑。

后续若采用 CBL/ECBL，另注册带版本的 `encoding` 和解码器。room 编号与实际 block 编号分开，显式保存映射；空 room 不进入 `layout`、连线或面积目标。实际 block 必须在所属 room 内，且最终硬软检查都针对实际 block。一般矩形布局不能默认无损转换成某个固定规模的 CBL。

## 第二阶段调用与结果

```python
refine(problem: ProblemInput,
       initial: InitialPlacement,
       budget: SearchBudget) -> SearchResult

optimize_geometry(problem: ProblemInput,
                  topology: Topology,
                  warm_start: "float64[N,4]",
                  max_seconds: float,
                  seed: int) -> GeometryResult
```

两接口对调用方输入只读，返回独立数组。搜索器初始化时固定目标配置、几何求解器版本和容差，并加载模型；不在每个动作上重新加载。每次几何调用的种子从 `SearchBudget.seed` 与调用序号确定性派生，其规则随实现版本记录。

| `SearchBudget` 字段 | 语义 |
|---|---|
| `max_steps` | 非负整数，最多尝试的动作数，拒绝动作也计数 |
| `max_geometry_calls` | 非负整数，内层几何求解调用总上限，失败调用也计数 |
| `max_seconds` | 非负有限值，第二阶段总墙钟预算，含适配、评分、检查和策略推理 |
| `geometry_max_seconds` | 非负有限值，单次几何求解预算，还须受第二阶段剩余时间限制 |
| `seed` | 整数，控制策略采样、候选生成及几何随机性 |

任一预算上限为零时不尝试动作，返回检查后的初值。上层两阶段包装器负责扣除第一阶段耗时，将总预算中的剩余时间传给第二阶段。墙钟截止采用单调时钟；不能中断的外部求解若超时须如实记录，不能把这些上限声称为强实时保证。

`GeometryResult` 包含 `status`（`ok / infeasible / timeout / error`）、`layout` 和实际 `elapsed_seconds`。只有 `ok` 可携带候选矩形并进入接收检查；其余状态的 `layout=None`。`ok` 仍须独立检查候选拓扑及硬约束。内层在限时内返回一个检查合格的可行解即可，不要求证明几何全局最优；训练与推理采用相同版本、容差和预算规则。

v001 在签名末尾提供可选关键字 `config: GeometryConfig`，并向结果增加可选的 `cost`、`objective_id`、`soft_violations` 和 `diagnostics`。它使用固定尺寸位置 LP 与有限精确面积 z 候选，`infeasible` 仅表示所试尺寸未获得可行解。公共入口见 [geometry.py](../ml/layout_refinement/geometry.py)，算法与独立依赖见 [DESIGN.md](../ml/layout_refinement/experiments/versions/v001_lp_geometry/DESIGN.md)。这些是 v1 的兼容扩展；外层仍只接收 `ok` 并保留自身回退布局。

`SearchResult` 包含以下字段：

| 字段 | 约定 |
|---|---|
| `schema_version` | `1` |
| `layout` | 实际检查通过、代理目标最小的 `float64[N,4]` 布局，初值参与比较 |
| `status` | `completed` 正常结束；`budget_exhausted` 达到预算；`initial_only` 未能完成一次合法候选评价 |
| `stop_reason` | 具体停止原因，如 `max_steps`、`max_seconds`、`zero_budget`、`no_legal_candidate` |
| `initial_cost`、`best_cost` | 同一个固定代理目标下的初值和输出成本，越小越好 |
| `objective_id` | 目标定义、归一化参数及配置指纹对应的版本标识 |
| `steps`、`geometry_calls` | 实际动作尝试数和实际内层调用数 |
| `elapsed_seconds` | 完整第二阶段实测时间，包含失败尝试 |

停止时优先用实际原因：达到任一预算记 `budget_exhausted`，即使没有合法候选；零预算特记 `initial_only/zero_budget`。`initial_only/no_legal_candidate` 用于预算未耗尽但候选已穷尽的情况。输出必须满足 `best_cost <= initial_cost`（在记录的数值容差内），成本相同保留更早的布局。该保证仅针对固定代理目标，不能推出官方分数必然改善。

## RL 状态、奖励与约束

环境状态至少包含输入问题、当前拓扑、当前已优化矩形、当前代理成本和剩余预算；另保存最佳合法布局。允许搜索轨迹暂时变差，但最后输出最佳布局。若允许纯平移动作，也必须经同一执行及评价路径。

每个 `step` 按下列顺序执行：

1. 根据硬性不可变信息屏蔽明显非法动作，生成候选拓扑或移动要求；尝试数加一。
2. 在剩余预算内调用几何执行层，调用数加一。固定拓扑时只优化该拓扑允许的尺寸与位置；warm start 使用当前矩形。
3. 检查返回矩形的拓扑一致性、非负与有限值、正尺寸、非重叠、自由模块面积 ±1%、固定宽高和预放置几何。硬约束不靠奖励权重兜底。
4. 合格后计算输入可得的固定代理成本 `J_candidate`，奖励为 `J_current - J_candidate`，更新当前状态；优于历史最佳时更新输出缓存。
5. 非法、超时或求解失败时回滚当前拓扑与矩形，给予配置中固定的有限负奖励，记录原因并保留最佳布局。不能用非法矩形计算正常成本差，也不能将执行失败藏成有效转移。

动作合法性掩码不能替代几何检查。探索期间可以接受合法但收益为负的候选；初始布局在搜索开始前即进入最佳缓存。正常预算终止保留这份缓存，程序错误则明确记录并按错误处理策略退出。

奖励使用**内层几何优化之后**的实际布局，不只看拓扑编码或未优化的坐标。若每步内层求解过贵，可在动作选择时使用学习代理或快速筛选，但被执行的动作仍走上述评价流程；筛选不能读取官方隐藏参考。

`J` 只依赖允许输入、候选矩形和已冻结的训练参数，例如归一化后的连线、外框面积及软违反项。`objective_id` 必须绑定公式、各项权重、归一化、容差和参数指纹；这些量在一次搜索中固定，不能每步根据候选重新缩放。官方评分需要的标签参考值不传入搜索。用第一阶段输入代理估计归一化尺度时也须固定版本并记录来源。

Grouping、MIB 和 Boundary 按官方口径计入软成本，默认不作为硬性动作屏蔽条件：Grouping 检查实际矩形的接触连通，MIB 检查同组实际尺寸，Boundary 检查最终实际模块外接框。room 相邻或外接框贴边都不能替代实际 block 的对应检查。双方共用约束口径；细节及硬检查容差以[评测指南](../GUIDE.md#官方求解接口)和版本配置为准。

## 数据、兼容与验收

第一阶段的合法输出是第二阶段的起点。遵守[数据隔离协议](DATA_PROTOCOL.md)：仅内部训练划分用于 RL rollout 和梯度更新，去重后的内部验证集用于选型；同一原始问题的多初值、多动作和多步轨迹不得跨划分。公开验证不得进入训练、奖励调参或本轮检查点选择，冻结算法、预算、目标及权重后再最终验收。

已有 [model.py](../ml/layout_refinement/model.py) 与 [train.py](../ml/layout_refinement/train.py) 保留候选收益回归接口：`feature_names / features[M,9] / gains[M]`。其中 `gains` 是一步成本差，不是累计回报、Q 值或 PPO advantage。RL rollout、旧策略概率、value、终止标志等使用独立带版本的数据格式，不能直接写入该训练文件冒充兼容数据。

实现完整交接时至少核对以下行为。当前几何组件仅进行了独立合成检查，尚未通过完整两阶段求解器的运行验收：

- 适配器调用第一阶段后，编号、单位、掩码与硬合法性保持正确；覆盖无连线、固定形状、预放置和空实例。
- 零预算返回初值；非法动作和几何超时可回滚；调用数、尝试数和实际时间包含失败路径；初值及输入数组不被修改。
- 修改拓扑后先内层优化再评价；输出满足候选拓扑，环境当前状态与实际矩形一致，最佳缓存只接收合法布局。
- 随机、贪心、模拟退火和 RL 对照使用相同初值、几何执行层、目标与预算，报告质量和完整时间，区别搜索开销与收益。
- 集成求解器在新版本中用 `project/scripts/test_optimizer.py` 做最终公开验收，基本用例 `0 49 99` 并加 `--require-feasible`；完整 `solve` 包括两阶段及检查，模型初始化另列，GPU 分阶段计时显式同步。

源码、方案、配置和结果摘要进入 Git；原始布局、rollout、完整日志与模型权重分别留在阶段本地 `runs/`、`data/`、`checkpoints/`，按现有忽略规则管理。第一次集成记录第一阶段版本与权重指纹、RL 版本与权重指纹、`schema_version`、`objective_id`、预算、随机种子和环境。

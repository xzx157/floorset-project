# PPO 观测协议 v2：完整软约束统计

本协议用于 `v010_soft_observation`，策略格式为 `ecbl_ppo/v2`，观测标识为 `ecbl_raw_soft/v2`。外部问题、初值、固定 room 几何和 SearchResult 继续遵循 [几何 v2](RL_HANDOFF_V2.md) 与 [搜索 v3](RL_SEARCH_V3.md)。旧 `ecbl_ppo/v1` 的 9/28 维观测保持归档。

## 统计对象与口径

观测只使用允许的 solve 输入与当前原始解码布局，不读取标签、官方参考指标或搜索后的候选答案。当前状态与所有入选动作候选使用同一个 `evaluate_soft_constraints`，与 InputObjective 的软罚定义一致。计算观测不调用尺寸搜索或位置 LP。

令 `D=max(1,N_soft)`，新增四个状态分量：

| 字段 | 值 |
|---|---|
| `boundary_violations_relative` | 实际 block 的 Boundary 违反数 / D |
| `grouping_violations_relative` | Grouping 接触图连通分量超额数 / D |
| `mib_violations_relative` | MIB 不同形状数超额数 / D |
| `soft_violations_relative` | 上述三项之和，即完整 V_rel |

`N_soft` 是与奖励一致的最大软违反数：有 Boundary 要求的模块数，加各 Grouping/MIB 组大小减一的总和。Grouping 要求正长度边接触；MIB 按宽高四位小数判同形；Boundary 相对实际 block 外接框检查。无软约束时四项全零。原 `boundary_miss` 保留，它的分母是有 Boundary 要求的模块数，与新增 Boundary 分量的分母不同。

## 状态与动作

`state[13]` 为旧九维状态依原序排列，再追加上述四项。Actor 的 `moves[K,36]` 按下列顺序构造，K 默认最多 8：

1. 当前 `state[13]`。
2. 旧五项变化：宽、高、面积、线长与 Boundary miss。
3. 新四项变化：候选软约束分量减当前分量，负值表示违反减少。
4. 原五维动作类型独热编码。
5. 原九维动作局部上下文。

Critic 使用同一 `state[13]`。训练与推理共享同一个环境实现、统计对象和候选顺序；不存在仅训练可见的软约束特征。尺寸与 LP 优化结果用于奖励及历史最佳缓存，不写回原始拓扑状态。因此此处 V_rel 是原始状态的统计，与优化后奖励的 V_rel 可以不同。参考尺寸在拓扑搜索中固定，MIB 变化项可能始终为零，仍如实保留。

## 检查点兼容

v2 检查点同时记录策略格式、观测标识、全部特征名及搜索/尺寸配置。v2 加载器拒绝直接加载 v1；v1 加载器也不能读取 v2。显式迁移按特征名复制旧输入权重，新增输入权重置零，保留 Actor/Critic 其余参数，从而在继续训练前精确保持旧输出。迁移不等于模型已利用新增信息；继续训练后需核对新增输入权重和实际观测变化。

修改字段顺序、归一化或统计语义时，创建新算法版本并提升相应观测/检查点版本。旧权重、轨迹及历史实验不覆盖。

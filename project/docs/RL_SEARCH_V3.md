# v3 外层搜索协议

第一阶段沿用 v1 的合法布局和七个允许输入，几何层沿用 [v2 的固定 room 协议](RL_HANDOFF_V2.md)。本版改变外层状态转移、奖励时机和停止条件。

每步只选一个拓扑动作。当前搜索状态包含原始问题、新拓扑、固定参考宽高以及按此候选拓扑解码的未优化几何。动作选择、掩码和执行仅依赖这些输入、步数与随机种子。训练逐步在副本上计算尺寸优化后的奖励，推理仅在轮末评估。几何评分失败或变差也保留已经执行的拓扑转移。优化所得矩形独立保存在历史最好合法解中。训练和推理均在轮末从同一未优化状态继续。

外层结果 schema_version 为 3。steps 为实际拓扑动作数，geometry_calls 为尝试的逐尺寸几何调用数，evaluations 为拓扑尺寸搜索次数（训练含起点），episodes 为实际已评价轮末数。初值参与历史最佳比较。零预算、未发现候选或无法得到新的合法优化解时均可返回已经硬检查的第一阶段布局。可用性和入口见[第二阶段说明](../ml/layout_refinement/README.md)。

外层调用为 `TopologyRefiner.from_checkpoint(path).refine(problem, initial, budget)`。第一阶段可只给合法矩形，或在可选 topology 字段传入 ecbl/v1 的 S/L/T。S 包含每个原模块 ID 恰好一次和多个字符串 FB。L 每一位对应一次插入，T 为以 0 分隔的接点数一元编码。扩展因子指定槽数下限，diagnostics 记录实际有效因子。

SearchConfig 调节每轮步数、连续未改善轮数、策略候选数、尺寸试探数与步长。SearchBudget 控制全程步数、轮数、逐尺寸几何调用数、总墙钟和单次几何限时。训练在当前点评价失败时给有限负奖励，恢复可行后的第一步奖励为零，随后继续使用相邻分数差。历史最佳与停止判定只在轮末更新。整次搜索达到硬上限时保留之前已验收的最佳布局。

## 尺寸退火变体

v006 使用同一交接、动作状态和 SearchResult 接口。训练在起点与每步评价，推理在初始拓扑和各轮末评价。初始拓扑评价计入 `evaluations`，可参与最优布局比较，`episodes` 仍统计真正执行拓扑动作的轮。状态继续使用参考宽高与未优化位置。`size_trials` 包含快速解码筛选的尺寸提案，`geometry_calls` 统计实际调用位置优化器的次数，`lp_calls` 统计实际求解 LP 的次数。[v006 设计](../ml/layout_refinement/experiments/versions/v006_annealed_sizing/DESIGN.md)

## 初始拓扑优先变体

v008 先运行初始尺寸评价，再根据已执行评价的耗时预留每次轮末评价的时间和 LP 次数。临近预留时间可在已到达的拓扑结束短轮。出具可行布局的轮末用于停滞计数。将拓扑步数或轮数设为零时，只评价初始拓扑。`diagnostics.sizing_passes` 记录各次尺寸评价。训练沿用 v006 的逐步评价路径。[v008 设计](../ml/layout_refinement/experiments/versions/v008_sizing_first/DESIGN.md)

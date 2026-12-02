# v039 论文映射

## Learn to Floorplan

论文使用 DQN、replay、目标网络和退火探索，在“当前状态采样邻居 + accept/reject”上学习局部搜索。关键不是扩大网络，而是状态包含：

- 当前能量；
- 候选能量；
- 历史最低；
- 路径平均；
- 历史最好后平均；
- 采样邻居最低；
- 受影响模块和搜索进度。

本版对应实现：

- `features.py` 包含当前/父节点、候选、历史最好、菜单统计和进度；
- `collect.py` 为候选单独构造短程 future raw rollout；
- `q_model.py` 使用 replay batch、ensemble 和候选菜单 ranking loss；
- `portfolio.py` 保留 raw beam，只在新增探索路径中使用 Q。

未完全复现：论文的长 episode DQN 和 target network；本版数据规模小得多。

## GoodFloorplan

论文用 GCN 编码 netlist，并用 A2C 在采样邻居上决定接受/拒绝。当前实现没有完整 GCN/HyperGCN，而是把块面积、连接、引脚、Boundary、Grouping/MIB 和 CBL 动作位置压成关系特征。

本版吸收了其两个核心点：

- 搜索控制必须看整题图上下文，而不是只看被移动块；
- 不应让学习策略无条件替换强的 raw 控制。

## Generalizable Floorplanner through CBL

论文强调 CBL 的顺序动作表示、动作 mask、action embedding 和跨规模参数共享。本版沿用 ECBL 合法编码和动作 mask，并加入 relocate 动作；但未实现论文的 HyperGCN、block-id softmax 和完整 CBL 构造式 PPO。

## Hybrid RL + GA

论文把 GA 作为全局探索、RL 作为局部精修。本版用 global swap/relocate 和独立 global/Q 搜索提供全局分支，但未实现 B*-tree population、crossover 和 death probability。

## 结论

本版验证了“raw 保底 + Q 额外探索”的工程链路，但没有得到稳定的最终布局收益。下一步若继续，应优先实现：

1. 真正的 GNN/HyperGCN 状态编码；
2. 多步 replay-Q，而不仅是单步候选价值；
3. GA population 与 RL 局部搜索的完整分工；
4. 用更多内部实际 sizing 标签训练 Q，并在三个以上独立种子上验证。

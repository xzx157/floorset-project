# v039 关系化前瞻 Q 与 raw 保底 portfolio

## 目标

本版检验三个问题：

1. 扩大 ECBL 邻域到全局 swap/relocate 后，能否产生 raw beam 之外的候选盆地；
2. 让 Q 预测候选的未来 raw 改善或真实 post-sizing 成本，能否选出 raw 排序遗漏的候选；
3. RL 只在新增探索名额中生效、raw beam 与最终 raw 保底不变时，能否得到独立增益。

公开数据不参与训练、阈值选择或 checkpoint 选择。全部训练和内部解释使用 FloorSet-Lite 训练分片及去重后的内部验证分片。

## 论文映射

- `Learn to Floorplan through Acquisition of Effective Local Search Heuristics`：当前/候选/历史最优代价、搜索进度、受影响模块、future return 和 replay Q。
- `GoodFloorplan`：合法邻居上的接受/拒绝式搜索和 A2C 思路；本版保留 raw beam，只把 Q 用于探索和候选价值。
- `Generalizable Floorplanner through Corner Block List`：使用 CBL/ECBL 动作、状态位和候选关系特征；本版未实现完整 HyperGCN。
- `A Hybrid Reinforcement Learning and Genetic Algorithm`：全局探索与局部 RL 分工；本版用 global relocate 提供全局分支，未实现完整 GA population/crossover。

## 动作空间

保留原始 ECBL 动作：

```text
swap, swap_fb, turn, grow, shrink
```

新增：

- 任意位置 swap，包括远端块交换；
- relocate：把一个 CBL insertion record 移到新的插入位置；
- 基于当前期望中心、Boundary、Grouping 和连线需求的结构引导全局动作；
- 随机全局 swap/relocate，用于维持探索多样性。

所有动作仍通过 `Decoder` 重新解码，非法结构和非法 wall graph 直接拒绝。

## 状态动作特征

基础特征沿用 36 维 ECBL soft observation，并增加：

- 动作类型、源/目标插入位置、移动距离；
- 受影响块的面积、连接权重、引脚权重、Boundary、Grouping/MIB 规模；
- active room 变化；
- Actor prior、菜单 raw 排名/gap、父节点相对初始代价；
- 历史最好 raw、搜索进度、菜单均值和方差。

最终特征为 67 维，不读取标签、真实参考或官方评分对象。

## 两种 Q 目标

### future raw Q

对一个候选单独执行 2 跳短程 raw rollout，以该候选未来可达到的最好 raw 布局为目标：

```text
target = 100 * log(parent_raw / best_future_raw)
```

这比用最终成对布局训练 PPO 更稠密，但仍然是 raw 代理。

### post-sizing Q

从内部训练搜索状态采样候选，对每个候选执行 4 次真实固定 room LP，目标为：

```text
target = 100 * log(initial_post_sizing_cost / candidate_post_sizing_cost)
```

这是实际 sizing 后成本，不是官方参考或公开标签。训练和验证按原始题隔离。

## 训练与推理

Q 网络是 3 个 64 隐层 SiLU MLP 的 ensemble。损失由选中候选回归和候选菜单 pairwise ranking 组成；集成标准差用于不确定性折扣。

推理分两种：

1. `stock_q`：stock raw beam 完全不变，只在最终入围中加入一个 Q 名额；
2. `extra_global_q`：保留完整 stock raw search，再增加独立 global/Q 搜索，合并后做共享 sizing。

所有对照使用同一内部题、同一参考模型、同一 4-LP 精评配置。`extra_global_q` 使用更多 fast score，因此时间不宣称等价。

## 采用边界

只有同时满足以下条件才允许替换默认入口：

- 两个以上独立抽样种子的加权和普通均值不退；
- 胜平负不由单一题主导；
- 回退不是由 Q 最终名额替代 raw 名额造成；
- 增量收益能够覆盖额外 fast score 和 sizing 时间。

本版没有满足这些条件，保留为研究入口。

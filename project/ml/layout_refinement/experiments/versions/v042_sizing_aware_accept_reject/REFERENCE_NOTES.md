# v042 论文映射

## GoodFloorplan

本版比 v041 更接近 GoodFloorplan 的交互：

- 神经网络输出 accept/reject；
- critic 估计当前状态价值；
- reward 与动作后的布局成本相关；
- 策略在局部搜索路径中多次决策。

仍不同：

- 本版 state-action 输入混合 HyperGCN 和 67 维人工上下文；
- proposal 限定在 raw 前八名；
- 未使用论文规模的数据和 episode。

## Learn to Floorplan

本版保留 accept/reject 和 local search MDP，但使用 on-policy clipped actor-critic；未复刻 DQN replay/target network。

## Hybrid RL+GA

本版把 RL 精修 child 重新写入 GA population，而不是只放 archive；这补上了 v040/v041 的主要差距。GA 使用 ECBL record crossover，而不是论文的 B*-tree subtree crossover。

## Generalizable Floorplanner through CBL

本版仍从完整布局做局部编辑，不是从空 CBL 顺序构造。动作也没有采用 query-key 对全部合法 block 的 attention 选择。

## 结论

动作和奖励已经向论文靠拢；负结果说明“二元动作 + actual sizing reward”本身仍不足以在小数据下学到稳定收益。下一步若要复刻 Generalizable，应实现完整部分 CBL state 和 action-set attention，而不是继续调 PPO 超参数。

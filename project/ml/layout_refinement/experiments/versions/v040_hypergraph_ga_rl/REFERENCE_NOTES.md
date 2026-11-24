# v040 论文映射

## GoodFloorplan

GoodFloorplan 用 GCN 编码 netlist，并用 actor-critic 在局部搜索中控制接受/拒绝。v040 对应实现：

- `HyperGraph.from_problem` 构建 block/net/Grouping/MIB 超边；
- `HypergraphPolicy.encode` 使用两层 HyperGCN；
- `HypergraphPolicy.score_actions` 对合法 ECBL 邻居输出动作 logit；
- `train.py` 使用多步 reward、value baseline 和 clipped PPO。

当前动作空间限制在 raw 前五名邻居，避免策略学习早期因大回退失去有效 basin。

## Generalizable Floorplanner through CBL

论文使用 CBL 顺序动作、action embedding、HyperGCN 和 PPO。v040 沿用 ECBL/CBL 动作和 hypergraph encoding，但：

- 未实现完整 node-id transformer；
- 未实现按 block 逐个构造的 CBL sequence；
- 动作仍来自现有合法拓扑的局部编辑，而不是从空布局构造。

## Hybrid Reinforcement Learning and Genetic Algorithm

论文使用 GA 做全局探索、RL 做局部搜索。v040 对应实现：

- structured ECBL crossover；
- mutation、elitism、tournament 和 aging；
- GA 与 RL 独立 RNG；
- RL archive 只增加候选，不改变 GA 主 population。

未实现 B*-tree subtree crossover，因此 crossover 是 ECBL insertion-order 重组。

## Learn to Floorplan

论文的 state/history 特征和 replay DQN 仍保留在上一版 v039；v040 使用多步 on-policy clipped actor-critic，不再只做单步候选回归。

## 当前决定

实现可运行，并且 RL archive 相对 GA raw 在 12 个内部验证题上取得 `3胜/9平/0负`。但 GA 整体仍弱于 stock raw，因此本版不替换默认入口。

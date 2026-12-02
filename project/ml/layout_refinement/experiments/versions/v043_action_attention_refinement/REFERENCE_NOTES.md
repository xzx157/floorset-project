# v043 论文映射

## GoodFloorplan

本版沿用其完整布局上的图状态、Actor-Critic 和局部搜索奖励，并加入 CBL 结构特征。差异是：

- 状态编码混合 HyperGCN 与 ECBL 端点特征；
- 训练 episode 数量远少于论文；
- 动作集合是 ECBL 邻域菜单，而不是论文原始 floorplan 动作空间。

## Generalizable Floorplanner through CBL

本版吸收了其中真正适合 refinement 的部分：

- CBL 插入顺序、方向、覆盖和虚假房间进入 state；
- 对当前合法动作集合做 query-key attention；
- 使用有界余弦 attention 处理可变大小 action set。

本版**没有**实现从空 CBL 开始的逐块生成。原因是当前系统接收第一阶段合法布局，逐步构造会让中间状态不可行，也改变了任务定义。论文中的 partial CBL state、固定轮廓和从零生成因此仍是明确的剩余差异，而不是待修补的实现漏洞。

## Learn to Floorplan through Local Search

本版使用 clipped PPO 而不是 DQN replay。真实 sizing 奖励只用于训练和终止信号；推理仍然只使用输入问题、当前布局和搜索上下文。与论文相同点是多步局部搜索 MDP；不同点是 ECBL record 动作和 15-D 端点描述。

## Hybrid Reinforcement Learning and Genetic Algorithm

本版保留 GA 的 elite/aging/crossover，并让 RL 精修 child 可以进入 offspring 和 population。P0W 额外运行了一个与 GA+RL 实际 raw 评估数相同的 GA matched 基线，避免把 RL 失败误归因于额外计算量。GA 使用 ECBL record crossover，而不是论文的 B*-tree subtree crossover。

## 剩余差异

1. 训练规模：论文使用数百到数千 episode、长轨迹和大 replay；本版是 6 题、24 条短 episode。
2. 目标：论文部分工作优化固定轮廓或从零 CBL 生成；本版在已有合法布局上精修。
3. 动作表示：本版的 attention key 由受影响的 ECBL record 构成，没有逐层生成完整 CBL 序列。
4. 特征：CBL 墙坐标是离散 ECBL 编号的归一化表示，不是论文中的连续几何表示。
5. 调度：最终候选仍主要按 raw cost 入围，因此真实 sizing reward 与最终 LP 选择之间仍存在一小段代理误差。

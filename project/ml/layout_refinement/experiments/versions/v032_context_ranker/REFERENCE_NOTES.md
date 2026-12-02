# 论文中的 RL 设计对本项目的影响

## GoodFloorplan 类局部搜索

`Learn to Floorplan through Acquisition of Effective Local Search Heuristics` 将 floorplan 局部搜索建模为：

- 状态：当前完整解及搜索历史；
- 动作：在采样到的少量合法邻居中选择一个，或拒绝移动；
- 特征：当前/邻居/历史最低/平均能量、当前解相对历史最好位置、受影响模块比例和搜索进度；
- 奖励：能量下降，并对拒绝更好邻居、接受明显更差邻居给负奖励；
- 训练：off-policy DQN、经验回放、目标网络和退火 epsilon。

对本项目的直接启示：

1. 不应只依赖终局奖励训练整条路径；
2. 候选输入应包含 current/best-so-far/menu context；
3. 每次只从合法邻居和拒绝动作中选择，避免策略在超大菜单上失焦；
4. 评价昂贵的局部搜索适合 replay/off-policy，而不是每条经验只训练一次。

## Generalizable CBL floorplanner

`Generalizable Floorplanner through Corner Block List Representation and Hypergraph Embedding` 使用：

- 顺序构造 CBL；
- 超图网络表达 netlist；
- action mask 屏蔽已放置模块；
- PPO、GAE 和归一化奖励；
- action embedding 和冻结表示，使不同规模设计共享参数；
- 先监督预训练表示，再做 RL。

对本项目的直接启示：

1. 保持动作掩码和合法性过滤；
2. 奖励应跨规模归一化；
3. 表示学习可以先用真实候选标签预训练；
4. 在稀疏终局奖励下，仅增加 PPO 更新次数没有意义。

## 当前选择

项目已有 ECBL、合法动作掩码和真实 post-sizing 标签，因此最低风险路线是：

- 保留 raw 优先图搜索作为保底；
- 用上下文监督模型恢复 raw 尾部候选；
- 将“当前最优、邻居最好、搜索进度”加入候选特征；
- 只有跨原始题和多种子稳定超过 raw 后才扩大策略控制。

本版没有直接复刻 DQN：当前候选标签仍是离线单步比较，尚不能构造充分的下一状态 Q 目标。下一步应采集连续局部搜索轨迹和即时 post-sizing 奖励后，再做 replay-based Q 学习。

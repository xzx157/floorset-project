# v041 与论文机制的增量映射

本版延续 v040 的四条论文映射：

- GoodFloorplan：HyperGCN 关系状态和 actor-critic 局部控制；
- Generalizable CBL：ECBL/CBL 动作表示和结构关系；
- Hybrid RL+GA：GA 全局探索、RL 局部精修；
- Learn to Floorplan：历史状态与局部搜索回报。

v041 的新增部分直接针对 Hybrid RL+GA 中“GA 负责产生高质量、可组合的结构”的要求：

- 交叉单位从插入顺序升级为完整 `(block, L, T)` record；
- 用真实 Decoder 淘汰不合法 child；
- population 仍由 raw beam seed，避免 GA 在低质量区域消耗大量代数。

扩大 PPO 训练是验证泛化而非改变论文公式。实际结果表明训练量增加没有自动带来最终布局收益，因此策略质量判断必须使用等题 P0U，而不是只看 PPO loss 或熵。

# v036 论文映射

## GoodFloorplan

论文把 sequence-pair 状态、采样邻居、当前/邻居/历史最优代价、受扰动模块数、面积、步数和图卷积网络嵌入组合起来，使用 A2C 输出二元接受/拒绝。它的奖励是当前代价相对候选的改善，训练是长程 episode。

本仓库的对应关系：

- 状态：`v033_replay_q/features.py` 的当前父节点、候选 relative raw cost、历史最优和搜索进度；
- 邻居：现有 ECBL `candidates` 生成的合法拓扑；
- 动作：`raw`、`q`、`q_gated` 的接受/拒绝；
- 奖励：`100*log(current_cost/candidate_cost)`；
- 图/结构信息：现有 Actor 结构特征与 Actor prior。

尚未复现的部分是序列对状态和图卷积网络的完整等价实现；本项目继续使用 ECBL、参考代理和实际 post-sizing 监督。

## Hybrid RL+GA

论文的 GA 负责全局探索，RL 在局部阶段做精修和接受/拒绝。v036 的 `raw` 与 `q_gated` 是局部精修的可测子问题；当前没有把 GA population 接入，因为本阶段先判断局部 RL 是否能在相同候选生成器和相同实际 LP 下带来独立收益。

## 结论用途

本版结果用于回答“局部接受/拒绝是否有效”，不是宣称已经复现论文的全局 GA 或大规模 A2C 训练。等预算 beam 结果表明，候选覆盖比额外接受策略更直接，因此 v036 保留为研究入口。

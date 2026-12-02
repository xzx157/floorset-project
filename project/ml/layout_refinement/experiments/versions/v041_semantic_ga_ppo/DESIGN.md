# v041 record-aware ECBL crossover + expanded PPO training

## 目标

v040 已经跑通 HyperGCN、seeded GA 和多步 PPO，但 crossover 只重组 S 序列，同时沿用父代 A 的全部 L/T，破坏了 `(block, L, T)` 的耦合。本版做两项独立改动：

1. 使用完整 ECBL insertion record 做 crossover；
2. 从 v040 policy 继续训练，扩大内部训练题数、episode 和轨迹长度。

## Record-aware ECBL crossover

ECBL 的每个位置是一个 record：

```text
(block_or_FB, insertion_direction, covered_frontier_count)
```

子代选择：

- 从父代 A 复制一段 record；
- 从父代 B 复制其后缀 record；
- 保留 record 自带的 L/T；
- 修复重复和缺失 real block ID；
- 重新编号 false block；
- 对每个候选 cut 重新 Decoder 解码并评分；
- 在合法 child 中选择 raw cost 最低者。

这比 v040 的“只交叉 S，L/T 全部来自 A”更接近真正的结构性 crossover。

## Expanded PPO training

训练集从 6 题扩大到 12 题：

- 六个规模各 2 个内部训练题；
- 每题 8 个 episode；
- 每 episode 6 步；
- warmstart 每题 3 个 episode；
- 从 v040 `hypergraph_ppo_20261125.pt` 继续训练；
- 24 次 clipped PPO 更新；
- 240 个 warmstart 菜单。

## 推理

GA 仍使用 seeded population、tournament、elitism、aging 和独立 RL archive。RL 只在 raw 前五邻居内选择，因此不会在单步中大幅离开有希望的 basin。

## 预算

P0U 使用：

- stock：512 fast score；
- GA：128 beam seed，最多 256 GA raw evaluation；
- GA+RL：同 GA 路径，额外约 108 RL raw evaluation；
- sizing 上限 28 LP。

## 当前采用判断

semantic crossover 保留为 v041 研究算法。扩大训练的 v041 policy 在内部 P0U 中没有超过 v040 父策略，因此当前研究配置使用 v040 policy，v041 expanded checkpoint 只作为负结果保存。

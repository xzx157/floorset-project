# v043 结果

## 训练

使用 6 个内部训练题（21/40/60/80/101/120 模块各 1 题）、每题 4 个 GA child：

- 24 条 sizing-aware episode；
- 每条最多 5 步 ECBL 精修；
- 60 个 listwise warm-start 菜单；
- 8 次 clipped PPO 更新；
- `ranking-loss-weight=0.5`；
- 最终 checkpoint：`action_attention_policy_v3_20261125.pt`。

稳定化后的 warm-start 均损为 `1.666627`，PPO 训练中的 actor entropy 约 `1.96–2.25`，没有出现 v042 的熵塌缩。真实 sizing 终止奖励分布：

| 正奖励 | 零奖励 | 负奖励 | 均值 |
|---:|---:|---:|---:|
| 6 | 16 | 2 | 1.231782 |

一次训练中部分 21 模块 episode 出现约 `+10` 的 sizing 改善，说明真实 sized reward 能产生稀疏但有效的正负信号；但其方差仍远大于 raw dense reward。

## P0W

内部验证使用同题、同初值、同 seed 的 stock raw、GA raw、GA+RL 和 matched GA。matched GA 使用与 GA+RL 实际相同的 raw 评估预算，并保留相同的 28 LP 上限。

### 关闭 improvement-only 过滤

v2 policy 的 attention 会直接沿策略 argmax 走，存在移动到 raw 更差邻居的情况：

| 方法 | 加权 Cost | 对 GA raw |
|---|---:|---:|
| GA raw | 1.2409562284 | — |
| GA+RL | 1.2409562284 | 0胜/6平/0负 |

### improvement-only + RL child 注入 population

v3 policy 只在 raw 改善候选集合内做 attention 选择；RL 精修 child 会进入 offspring/population：

| 方法 | 加权 Cost | 普通均值 | 对 GA raw |
|---|---:|---:|---:|
| GA raw | 1.2409562284 | 1.3139267112 | — |
| GA+RL | 1.2410382956 | 1.3271492824 | 1胜/4平/1负 |
| matched GA | 1.2327767341 | 1.2958714439 | — |

GA+RL 在一题改善了 raw 和 sized cost，但在另一题把更优 GA population 替换成 raw 更好、sized 更差的候选，导致聚合略回退；匹配 raw 的纯 GA 基线仍更好。

### improvement-only + archive-only

把 RL 结果限制在 archive，不让 RL child 改写 population：

| 方法 | 加权 Cost | 对 GA raw |
|---|---:|---:|
| GA raw | 1.2409562284 | — |
| GA+RL | 1.2410386174 | 0胜/5平/1负 |
| matched GA | 1.2327767341 | — |

archive-only 消除了 population 扰动，但也基本消除了 RL 对最终赢家的作用；仍有一题因为 RL archive 候选进入 finalist 而使 sized cost 回退。

## 结论

本版已经把状态、动作、GA 接入和真实 sizing 终止奖励补齐，并修复了大图上的数值不稳定；但没有取得稳健的最终布局收益。最终选择：

- 保留 v043 作为 action-set attention refinement 的完整研究实现；
- 不替换默认 `v032_deferred_quality`；
- 后续若要继续增强 RL，优先增加真实 sizing 标签覆盖和 finalist 选择监督，而不是继续单独调 PPO 超参数。

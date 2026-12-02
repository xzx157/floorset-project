# v025 PPO entropy ablation

本版从同一个 v023 uniform pairwise 监督 Actor 出发，只改变 PPO 熵正则系数，验证熵是否破坏已学排序或影响最终布局。

全程不使用 GroupFlow。

## 消融变量

固定：

- 父 Actor：v023 pairwise；
- 3 次 PPO 更新；
- 每次 2 个图；
- 6 个代表规模；
- 256 快评分；
- 32 尺寸提案；
- 4 个候选 LP；
- 训练与搜索种子。

只改变：

```text
entropy = 0
entropy = 0.001
entropy = 0.01
entropy = 0.03
```

## 审计

每份检查点同时记录：

- v023 内部验证菜单的加权 top-1 regret；
- pairwise accuracy；
- 归一化策略熵；
- 平均最大动作概率；
- P0E 官方 R=1 加权成本；
- 相对监督 Actor 的搜索图变化。

所有最终布局方法使用相同实际 LP。

## 边界

- PPO 训练图奖励全部为 0，因此本版主要检验熵与价值基线在无有效奖励时的行为。
- 本版不新增排序标签，不改变 Actor 观测。

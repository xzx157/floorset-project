# v023 rank-supervised structural Actor

本版把结构 Actor 的训练从稀疏终局 PPO 奖励改为真实 post-sizing 候选排序监督，然后用边际 PPO 微调。所有数据来自训练参考布局的合法扰动，不使用 GroupFlow。

## 排序数据

对每个参考扰动实例：

1. 从根节点生成最多 64 个合法 ECBL 候选；
2. 按 raw cost、动作来源、深度和随机补位选择 12 个候选；
3. 每个候选执行真实尺寸退火和固定 room 位置 LP；
4. 保存 45 维 Actor 特征与精评后的 calibrated cost；
5. 以首个父节点的 raw 最优孩子继续生成第二个菜单。

训练划分和内部验证划分分别采集，菜单作为不可拆分样本。

## Pairwise/Listwise 监督

支持三种排序目标：

- pairwise logistic：更优候选应获得更高 Actor score；
- listwise cross entropy：以候选真实成本构造目标分布；
- both：两种梯度相加。

监督只更新 Actor 的 `actor_w/actor_b/actor_out`，Critic 不变。

检查点按内部验证菜单的加权 top-1 regret 与 pairwise error 选择。

## PPO 微调

从监督 Actor 出发，使用 v022 的同图 raw 边际奖励继续 PPO：

```text
100 * log(raw_frontier_best / actor_frontier_best)
```

## P0E

固定比较 raw、旧 v2 Actor、v023 监督 Actor、v023 监督后 PPO Actor。所有方法使用：

- 相同参考扰动初值；
- 256 个快评分；
- 相同拓扑生成规则；
- 初始 4 LP 和候选 24 LP；
- 三个搜索种子。

## 边界

- 监督标签只覆盖有限菜单和每菜单 12 个候选。
- 内部验证菜单与 P0E 题来自同一内部验证划分，但不是同一候选池。
- Pairwise 的小幅收益不能外推为隐藏集保证。

# v033 replay candidate Q

## 目标

把监督单位从静态候选列表升级为连续局部搜索轨迹，并按 GoodFloorplan 类方法训练候选动作 Q：

- 当前状态为可精评拓扑；
- 每步生成 8 个合法邻居；
- 对每个邻居执行真实 post-sizing 评价；
- 记录即时奖励、选中动作和下一状态候选；
- 使用 replay、目标网络和 Bellman target 训练候选 Q。

## 轨迹

每步候选特征包含：

- 原 45 维 Actor 菜单/候选结构；
- Actor prior score；
- 菜单 raw 排名和 gap；
- parent raw 相对初始 raw；
- candidate raw 相对初始与 parent；
- 历史最好 raw；
- 搜索进度和菜单相对 parent gap。

轨迹分两批：

1. 初版：每题 8 候选菜单，用于验证连续状态和 Bellman 链路；
2. 扩展版：每题 16 候选菜单、每原始题 3 个参考扰动，用于缩小训练菜单与部署 64 候选菜单之间的分布差。

即时奖励：

```text
100 * log(current_post_sizing_cost / candidate_post_sizing_cost)
```

轨迹使用 `epsilon=0.25` 探索，其余步选择真实 post-sizing 成本最低的邻居。训练数据只使用训练切分，模型按独立验证轨迹的候选选择奖励选择 checkpoint。

## Q 学习

- 网络：54-64-32-1 MLP；
- GPU 无关的 CPU replay buffer；
- Bellman target：`reward + 0.95 * max_a' Q_target(s', a')`；
- 每 10 次更新同步目标网络；
- 附加候选 menu 的 pairwise ranking loss，使未选候选也提供梯度。

## P0N

三种渐进控制：

```text
q_final:  raw 搜索图，raw 5 + Q 1
q_search: Q 控制孩子/frontier，raw 前六精评
q_full:   Q 控制孩子/frontier，raw 5 + Q 1
q_limited: 仅 1 个孩子、4/128 frontier 和 1 个最终名额使用 Q
```

所有方法保持 256 快评分、候选池 64 和每例 28 实际 LP。

## 边界

- 不使用 GroupFlow；
- 官方 R=1 仅用于最终审计；
- 轨迹行为策略使用真实成本，属于 off-policy 数据；
- Q 是否进入默认入口由独立 P0N 结果决定。

# v022 structural Actor P0D

本版同时修改 Actor 观测和训练目标，但保持 v032/reference 图搜索控制强度不变。目标是把 P0C 暴露的“Actor 排序信号不可靠”与“Actor 控制权不足”分开验证。

全程不使用 GroupFlow、GroupFlow 缓存或后置质量模型。

## v3 观测

Actor 输入从 `ecbl_ppo/v2` 的 36 维扩展到 45 维。原有 36 维完全保留，新增 9 维菜单结构特征：

1. 是否为 guided swap；
2. candidate depth / max depth；
3. 当前菜单内 raw rank；
4. candidate raw cost 到菜单最优的相对 gap；
5. candidate raw cost 相对父状态的对数比；
6. candidate Boundary 违反率；
7. candidate Grouping 违反率；
8. candidate MIB 违反率；
9. candidate 总软违反率。

前 36 维从 v2 检查点逐列迁移，新增 9 维从零开始。Critic 仍使用 13 维状态。

## 新训练目标

原图 PPO 使用：

```text
100 * log(initial_sized_cost / final_best_cost)
```

训练奖励包含搜索图、raw 保底和尺寸搜索的共同收益。

本版改为边际目标：

```text
100 * log(raw_frontier_best / actor_frontier_best)
```

两者在同一图上使用相同候选评价配置：

- raw frontier：无 Actor 时 raw top-6 的实际精评结果；
- actor frontier：Actor 参与的入围结果；
- 两者都包含初始精评保底。

只有 Actor 优于同图 raw 前沿时奖励为正；相同为零，变差为负。

## P0D

固定比较：

- stock raw；
- 旧 v2 reference Actor；
- 新 v3 structural Actor。

三个方法使用相同初值、快评分上限、拓扑生成规则、初始 4 LP 和最终 6×4=24 候选 LP。

## 边界

- 本版只验证一次小规模开发预训练，不声称收敛。
- 新奖励非常稀疏；训练结果本身也属于实验对象。
- 没有使用公开集反馈。

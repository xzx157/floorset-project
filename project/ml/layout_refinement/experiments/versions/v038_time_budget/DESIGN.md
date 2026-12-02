# v038 公开预算时间受限验证

## 目标

v037 证明固定 fast-score 预算从 256 增加到 1024 有收益，但公开搜索同时受 `max_seconds`、screening 时间和最终 sizing 时间约束。本版回答：

1. 当前公开 refiner 在 10 秒内实际能用多少 fast score；
2. 512、1024、4096 上限是否在真实时限下产生不同质量；
3. 是否应该修改公开默认 `max_fast_scores=4096`。

## 公开路径

审计直接加载：

- 最新 v019 graph-advantage Actor；
- v013 reference model；
- v014 post-sizing forest；
- v015 deferred-quality refiner；
- `GuidedSearchBudget(max_seconds=10)`。

除 `max_fast_scores` 外，其余预算和模型完全相同。最终布局全部重新执行官方 R=1 评价。

## 数据

使用 reference-only validation starts，不从 GroupFlow 读取任何内容：

- 六个规模各 4 例；
- 主种子 `20261261`，比较 512/1024/4096；
- 独立复核种子 `20261262`，比较 512/1024；
- perturb 步数为 1、2、4、8；
- 两轮均无跳过案例。

公开路径的完整 sizing 是 7 次评价，每次最多 16 LP，因此上限为 112 LP；与固定 28 LP 审计不同。时间和最终候选数量不足时，实际 LP 会更少。

## 记录

每个预算记录：

- 官方 Cost 与硬合法性；
- wall time；
- 实际 fast score；
- 实际 LP 与 sizing 次数；
- topology trials、unique topologies、expansions；
- 顶层 stop reason；
- screening stop reason 和 screening 时间。

## 决策规则

只有同时满足以下条件才改公开默认：

1. 两个独立种子的加权 Cost 稳定改善；
2. 普通平均 Cost 不退；
3. 胜平负不是由单题主导；
4. 时限内最终 sizing 没有被更高 cap 挤掉。

本轮没有满足这些条件，因此默认预算保持冻结。

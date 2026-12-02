# v044 结果

## 标签与选择器

内部训练题采集到：

| 来源 | 标签 |
|---|---:|
| 局部 GA child 菜单 | 336 |
| 最终 action-RL/GA archive | 288 |
| 原始合并去重后 | 624 |
| raw 前12、实际训练行 | 288 |

selector v7 的训练排名指标：

| 指标 | 值 |
|---|---:|
| top-1 | 0.6667 |
| top-3 | 0.7500 |
| top-5 | 0.8750 |
| 最佳候选平均 rank | 1.4167 |

这些指标是训练集诊断，不是最终布局收益。

## P0X

内部验证使用 6 题，相同 28 LP 上限。实验设置：

- selector pool：raw 前 12；
- raw safety：3 个；
- selector slots：3 个；
- stock 256 fast score；
- GA 128 seed fast score、8 代、population 16；
- action RL 每代 1 条、3 步；
- matched GA 使用和 GA+RL 实际相同的 raw 评估预算。

结果：

| 方法 | 加权 Cost | 普通均值 | 可行 |
|---|---:|---:|---:|
| stock raw | 1.363599 | 1.434985 | 6/6 |
| GA raw | 1.367861 | 1.457288 | 6/6 |
| action-only RL | 1.390102 | 1.456644 | 6/6 |
| finalist selector | 1.390102 | 1.456644 | 6/6 |
| matched GA | **1.347325** | **1.398266** | 6/6 |

selector 相对 action-only RL 为 `0胜/6平/0负`；相对 matched GA 为 `0胜/2平/4负`。因此 selector 在训练标签上能识别最佳候选，但当前内部验证最终 archive 上没有产生新的赢家。

验证 archive 的离线诊断更直接地说明了这一点：selector top-1 为 `1/6`，top-3 为 `3/6`，与 raw 的同一指标基本相同；验证 sized-best 有若干候选位于 raw 排名较深的位置。

## 结论

- 真实 sizing 标签覆盖从局部 child 扩展到最终 archive；
- finalist 选择已经从硬编码 raw 排序变成可训练、可回退的 hook；
- 当前版本没有替换默认入口；
- 下一步应优先增加独立 archive 标签和验证题上的 selector校准，而不是再单独调 PPO。

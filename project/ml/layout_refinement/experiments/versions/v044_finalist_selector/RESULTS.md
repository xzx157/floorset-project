# v044 结果

## 标签与选择器

内部训练题采集到：

| 来源 | 标签 |
|---|---:|
| 局部 GA child 菜单 | 240 |
| 最终 action-RL/GA archive | 36 |
| 合并去重后实际训练 | 269 |

selector v4 的训练排名指标：

| 指标 | 值 |
|---|---:|
| top-1 | 0.8333 |
| top-3 | 1.0000 |
| top-5 | 1.0000 |
| 最佳候选平均 rank | 0.1667 |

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

## 结论

- 真实 sizing 标签覆盖从局部 child 扩展到最终 archive；
- finalist 选择已经从硬编码 raw 排序变成可训练、可回退的 hook；
- 当前版本没有替换默认入口；
- 下一步应优先增加独立 archive 标签和验证题上的 selector校准，而不是再单独调 PPO。

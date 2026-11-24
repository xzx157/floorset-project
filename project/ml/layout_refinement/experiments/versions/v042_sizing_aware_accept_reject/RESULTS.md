# v042 结果

## 训练

- 6 个内部训练题；
- 每题 4 个 GA child；
- 24 条 sizing-aware episode；
- 每条 5 步；
- 60 个平衡 warmstart 菜单；
- 8 次 clipped PPO 更新；
- 训练约 54.7 秒。

terminal sizing reward 分布：

| 正奖励 | 零奖励 | 负奖励 | 均值 |
|---:|---:|---:|---:|
| 5 | 11 | 8 | -1.010 |

这说明奖励链路已具备真实正负信号，不再是 raw-only 或全 reject 数据。但 actor entropy 在多次更新后接近 0，策略仍容易塌缩。

## P0V

同一套 6 例内部验证、stock 512 fast score、GA 128 seed、GA+RL 额外约 60 fast score、28 LP 上限。

### accept threshold 0.5

| 方法 | 加权 Cost | 普通均值 |
|---|---:|---:|
| stock raw | **2.329075** | **1.670927** |
| GA raw | 2.333901 | 1.638201 |
| GA+RL | 2.333901 | 1.638201 |

RL 与 GA raw 全部 6 例持平。

### accept threshold 0

策略每一步接受评分最高的 proposal，archive 增长，但最终赢家仍未改变：

| 方法 | 加权 Cost | 普通均值 |
|---|---:|---:|
| GA raw | 2.333901 | 1.638201 |
| GA+RL | 2.333901 | 1.638201 |

## 行为诊断

在验证菜单上，策略 accept probability 约 `0.06–0.13`，说明 PPO 主要趋向 reject。降低门槛后虽然接受更多动作，但没有产生新的最终最好布局。

## 结论

- sizing-aware reward、二元 accept/reject 和 RL-population 接入都已实现；
- 训练能出现正负真实 sizing 奖励；
- 当前小数据策略没有学出可靠的最终赢家识别；
- 不替换默认入口；
- 论文式下一步是 partial CBL state + action-set attention，而不是继续调阈值或扩 PPO。

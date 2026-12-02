# v037 快评分预算曲线

## 问题

v036 表明单路径长游走没有胜过同快评分预算的 raw beam。下一步需要回答：在不增加实际 LP 的情况下，扩大 raw beam 的快候选覆盖是否有稳定收益。

本版故意关闭 Actor、Q、尺寸质量预测和 GroupFlow，只改变 `max_fast_scores`，以隔离候选覆盖本身的效果。

## 数据与起点

使用 `ReferenceGraphCases` 的 validation 划分：

- 六个规模各 4 个案例，共 24 个；
- 起点由训练/验证参考布局的合法 ECBL 扰动产生；
- 扰动步数为 1、2、4、8；
- 抽样种子为 `20261260`；
- GroupFlow 不导入、不读取、不参与初值、候选、特征或评分。

## 对照

三个预算分支使用完全相同的：

- case 与 perturbed initial；
- proposal seed；
- root 和最终候选的 LP 随机种子；
- 6 个不同几何入围；
- 每例 28 次实际 LP。

唯一变化是累计 fast score 上限：

| 分支 | fast score 上限 |
|---|---:|
| `beam_256` | 256 |
| `beam_512` | 512 |
| `beam_1024` | 1024 |

搜索采用当前 raw 优先的 parent/children/frontier 规则，不使用 Actor 控制。

## 指标

- 官方 R=1 加权 Cost；
- 普通平均 Cost；
- 相对 `beam_256` 的逐例胜、平、负；
- 实际 fast score 与实际 LP；
- 按六种规模分别检查预算收益来自哪里。

## 采用边界

本版证明固定 fast score 上限从 256 提高到 1024 的收益，不直接修改公开 optimizer 的 10 秒预算。公开入口仍由时间、快速筛选和最终 LP 共同限制；切换默认前还需要用实际部署的 `max_seconds` 验证，避免把离线固定预算结果误当成完整公开计时结果。

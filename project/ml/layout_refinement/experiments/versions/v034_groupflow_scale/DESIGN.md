# v034 GroupFlow-start scale comparison

## 问题

v020-v033 的 P0 使用参考布局合法扰动作为初值，每个规模只抽取 1 个原始题，官方加权 Cost 约为 1.8。早期 GroupFlow 实验使用另一套 24 个内部验证初值，Cost 约为 5.08。两者输入分布和样本集不同，不能直接比较。

本版在同一批 GroupFlow 初值上运行当前搜索。

## 测试集

- 数据：FloorSet-Lite 已审计内部 `validation` 划分；
- 抽样：`per-scale=4`，种子 `20261125`；
- 六个精确规模：21 / 40 / 60 / 80 / 101 / 120；
- 共 24 题，与早期 v005/v006/v007 GroupFlow 报告使用相同的抽样函数和种子；
- GroupFlow 初始布局由仓库内冻结的 `v002_groupflow` 生成。

## 方法

| 方法 | 说明 | 计划 LP |
|---|---|---:|
| GroupFlow | 原始 GroupFlow 初值，不做第二阶段搜索 | 0 |
| fixed_sizing | 固定 GroupFlow 拓扑，把 28 LP 全部用于尺寸搜索 | 28 |
| topology_raw | 当前 raw 优先图搜索，初始 4 LP + 6 候选 x 4 LP | 28 |
| q_limited | 同一搜索，Q 只占 1 孩子、4 frontier 和 1 最终名额 | 28 |

所有方法在生成布局后使用同一官方 R=1 评分器和同一参考指标。

## 目的

1. 确认 GroupFlow 高成本样本是否能复现；
2. 检查新搜索的收益是否只在参考扰动样本上成立；
3. 在固定初值上比较拓扑搜索、尺寸搜索和受限 Q；
4. 给出后续扩大测试规模的可复用入口。

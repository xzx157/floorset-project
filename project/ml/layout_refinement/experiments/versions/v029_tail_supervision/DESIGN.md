# v029 tail-cache supervision

## 动机

v028 发现 raw 前六之外的第 49 位候选可以在 60 模块题上真实改善最终布局，但已有跨菜单 Actor 没有选中它。v029 因此把监督范围从“局部菜单前几名”扩展到完整 raw 搜索缓存的分位尾部。

## 数据

每题只运行一次 raw 控制的搜索图，从去重缓存中精评 32 个候选：

- raw 前六；
- 动作来源和深度代表；
- 覆盖整个 raw 排名区间的分位候选。

每条标签保留 45 维结构输入、真实 post-sizing 成本、动作来源、深度、32 位全缓存 raw 排名和缓存大小。

## 监督

提供三类恢复模型：

1. `TailRankingTrainer`：在 v027 模型上加入 raw/真实排序冲突的硬负样本权重；
2. `TailValue`：显式输入全缓存 raw 排名、相对 raw gap、Actor 分数与结构特征，以 pairwise 成本训练；
3. `TailClassifier`：预测尾部候选是否真正优于 raw 第一名，并用独立验证最小化恢复后 regret 来校准启用阈值。

最终名额提供三种消融：

```text
tail Actor:  raw 5 + tail Actor 1
tail value:  raw 5 + explicit tail score 1
portfolio:   raw 4 + tail Actor 1 + tail value 1
gated:       confidence >= threshold 时 raw 5 + tail 1，否则 raw 6
```

## P0J

所有方法共享同一搜索图、256 个快评分、32 个 proposal 和最终六个候选的 24 次实际 LP。部署时每个方法都只精评六个候选；审计日志额外记录不同方法候选的并集。

训练使用 `training` 划分，模型和阈值只使用独立 `validation` 划分选择。另用未参与模型选择的新采样种子检查泛化。

## 边界

- 不使用 GroupFlow；
- 官方 R=1 只在候选精评完成后审计；
- 尾部收益在当前小样本上不稳定，因此本版不替换 raw 默认策略。

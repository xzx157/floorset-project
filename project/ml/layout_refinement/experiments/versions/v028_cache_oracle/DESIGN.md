# v028 full-cache coverage oracle

## 问题

v027 的深层跨菜单模型提高了离线 pairwise accuracy，但 P0H 的最终成本仍与 raw 完全相同。该结果不能区分两种原因：

1. raw 前六已经覆盖完整搜索缓存中所有有用的赢家；
2. raw 前六之外仍有赢家，但现有 Actor 没有识别出来。

本版在不改变搜索图、候选生成和最终六个入围名额的前提下，直接测量这两种情况。

## P0I

每个验证题只运行一次 raw 控制的搜索图，固定 256 个快评分和四个菜单。随后从完整 `env.cache` 中去除重复几何，构造最多 32 个精评候选：

- raw 前六；
- 深层跨菜单 Actor 前六；
- 每个动作来源和深度的 raw 代表；
- 覆盖完整 raw 缓存的分位候选；
- 必要时用固定随机种子补齐。

所有入篮候选执行真实 sizing 与固定位置 LP，四种观察共用同一批结果：

```text
raw top-6
direct Actor shortlist (raw 5 + Actor 1)
32-candidate mixed-basket oracle
raw top-6 以外的 sampled oracle
```

P0I 只诊断覆盖，不把 32 个候选当作可部署预算。

## 约束

- 仅使用 reference 合法扰动，不使用 GroupFlow；
- 训练、验证和官方 R=1 评分口径不变；
- 候选、原始 raw 排名和 Actor 分数逐项记录，供下一版构造硬负样本；
- oracle 是采样下界，不是完整搜索缓存的理论上界。

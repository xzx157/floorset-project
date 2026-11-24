# v024 cross-menu quality ranker

本版把 v023 的“单菜单候选排序”扩展到“同一原始题的全部已评价候选排序”，目标是让 Actor score 可用于跨父节点最终入围。

全程不使用 GroupFlow。

## 数据单位

v023 标签按 `menu_id` 分组；本版按原始题 `group` 重新分组：

```text
原始题
├── menu 1: 12 个精评候选
└── menu 2: 12 个精评候选
```

一个分组包含 24 个候选，pairwise/listwise 目标对所有候选一起构造。真实成本仍是同一 calibrated objective 下的 post-sizing cost。

## 训练

从 v023 pairwise Actor 初始化，测试：

- uniform pairwise；
- 按 `exp(N/12)` 放大的 pairwise；
- uniform pairwise + listwise。

模型仍是 45 维 v3 Actor；训练只更新 Actor。

## 全局入围

新增 CrossMenuEnvironment，在候选生成时把 45 维 Actor 特征绑定到节点。

CrossMenuGuide 的最终入围：

```text
raw 最优 1 个
+ Actor 全局分数最高的 1 或 2 个
+ raw 顺序补足
```

Actor score 直接在同一题的多个父菜单之间比较，不再使用局部 prior。

HybridGuide 同时保留：

```text
raw 前 4
+ 局部 pairwise Actor 1 个
+ 跨菜单 Actor 1 个
```

## P0F

固定比较 raw、v023 局部 pairwise、跨菜单 1 名额、跨菜单 2 名额、混合入围。所有方法使用相同初始精评和 24 个候选 LP。

## 边界

- 跨菜单标签每题只来自两个父菜单，覆盖不到完整搜索图。
- 验证分组包含 24 个候选，不是完整 4096 快评分缓存。
- P0F 的负结果不能证明所有跨菜单质量模型无效，但证明当前标签深度不足。

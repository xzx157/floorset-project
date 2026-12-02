# v021 coverage graph P0C

本版迭代 raw 入围覆盖和 Actor 控制权，不改变 v020 reference-only Actor 权重、输入 schema 或 PPO 更新公式。目标是隔离两个问题：

1. raw top-k 是否漏掉尺寸优化后更好的候选；
2. 当前 Actor 的搜索影响是否被保底规则稀释。

全程不使用 GroupFlow、GroupFlow 缓存或由 GroupFlow 监督的后置质量模型。

## Raw coverage

stock raw 使用 v032 的原始规则：最多六个不同几何按 raw cost 排序，然后每个候选做完整尺寸/位置评价。

P0C coverage raw 改为：

1. 始终保留 raw cost 最低候选；
2. 按时序动作来源各保留一个候选；
3. 按深度各保留一个候选；
4. 在 raw 排名窗口内加入分位覆盖；
5. 最后用固定随机种子补足；
6. 形成 16 个不同几何；
7. 每个先做 1 LP 错评；
8. 用实际 1-LP 成本选前四；
9. 前四再各做 2 LP 复核。

候选策略总 LP 为 `16*1 + 4*2 = 24`，与 stock 的 `6*4 = 24` 相同。另共享初始精评的 4 LP。

## Strong Actor

stock Actor 控制：

- 8 个孩子中 2 个由 Actor 补充；
- 每四次扩展有一次由 Actor 选择父节点；
- frontier 最多 16/128 由 Actor 保留；
- 最终一个入围名额来自 Actor。

strong Actor 控制：

- 8 个孩子中 4 个由 Actor 补充；
- 每两次扩展有一次由 Actor 选择父节点；
- frontier 最多 32/128 由 Actor 保留；
- coverage 窗口保留两个 Actor 候选。

两版都保留 raw 保底，因此不是完全由 Actor 接管。

## P0C 方法

| 方法 | raw | Actor |
|---|---|---|
| stock_raw | v032 raw top-6 | 关闭 |
| stock_actor | v032 raw top-6 | 原控制强度 |
| coverage_raw | 16 候选覆盖率错评 | 关闭 |
| coverage_actor | 16 候选覆盖率错评 | 强化控制 |

四种方法使用相同内部验证初值、快评分上限、拓扑生成规则、实际候选 LP 和官方 R=1 外部评分。

## 边界

- 本版只修改选择和搜索调度，没有重新训练 Actor。
- coverage 生成的候选窗口和分位规则是小规模开发规则，不声称最优。
- P0C 的 18 个配对复用现有内部验证题，不是新的盲测。
- 结果用于决定是否继续扩训，不替代 v020 的官方入口验收。

# v043 action-attention refinement RL

## 目标

本版处理的输入始终是第一阶段生成的完整、硬合法的 ECBL 布局，以及由它与参考布局扰动得到的 GA child。因此本版**不实现逐块的顺序 CBL 构造**；顺序构造会把 refinement 变成 from-scratch construction，并使每个中间状态都必须重新证明可行，和当前问题接口不一致。

本版补充 v042 留下的三个关键差异：

1. 每个 real block 的 CBL 拓扑特征进入状态表示，包括插入顺序、插入方向、覆盖数量、墙坐标、共享墙数量以及虚假房间比例；
2. 策略在完整合法邻域菜单上做 query-key action attention，不再只做二元 accept/reject；
3. GA child 的 RL 精修结果可以进入 archive 和后续 GA population，同时真实 4-LP sizing 成本作为 episode 终止奖励。

## 状态与动作

静态图沿用 v040 的 block/net/Grouping/MIB 超图。每次编码将以下三部分拼接：

```text
HyperGCN static node features
+ dynamic layout geometry
+ CBL node features
```

CBL node features 为每个 real block 提供 `order_fraction`、`insertion_direction`、`cover_fraction`、四条墙坐标、`shared_wall_count` 和 real/false 房间比例。动作的 key 额外拼接受影响两个 CBL record 的 15 维端点特征，包括 real/active、token、位置、方向、覆盖和墙度数；这使 `swap_fb` 和搬到非活动 false record 的动作不会被压成同一个 real block。

动作空间来自当前完整合法 ECBL 邻域菜单，包含 `swap`、`swap_fb`、`turn`、`grow`、`shrink` 和 `relocate`。训练时策略在整个菜单上采样；推理时默认只允许 raw 改善的邻居，防止 attention 在尚未充分训练时把精修轨迹带向更差局部状态。

## 网络

```text
current layout + all legal candidates
           ↓
HyperGCN / LayerNorm
           ↓
candidate endpoint keys + 15-D CBL endpoint features
current state query + 5-D search context
           ↓
normalized query-key cosine attention
           ↓
Categorical action distribution + state value
```

加入 LayerNorm 和有界余弦打分是为了修复 v040 传播权重在大图上产生的数值爆炸。未归一化版本在 80/101/120 模块题上曾出现最高约 7108 的 logits，warm-start 最大交叉熵超过 2200；归一化后训练 logits 稳定在可学习范围。

## 训练奖励

每条 episode 从一个合法 GA child 开始，先做一次 4-LP sizing。之后最多执行 5 步局部 ECBL 编辑，每步：

- 采样完整合法菜单中的动作；
- 对动作产生的 raw topology 计算 dense raw improvement reward；
- 将 raw 序列中的最佳 topology 再做一次 4-LP sizing；
- 使用真实 sized cost 的相对 improvement 作为终止奖励；
- 终止奖励记到实际产生该最佳 topology 的 transition，而不是固定记到最后一步。

训练还加入 raw-cost listwise 辅助损失，要求 attention 在菜单内至少保持“最佳 raw 邻居”的排序能力；主损失仍是 clipped PPO 的 terminal sizing reward。这个辅助项不是未来信息，也不读取官方验证标签。

## GA 接入

训练侧从 stock raw beam 选种子，再做 ECBL mutation 生成 GA child。推理侧沿用 v042 的 GA population、elite、aging 和 semantic ECBL crossover；RL 精修结果可以：

- 写入 archive；
- 在产生 raw 改善时追加到 offspring，进入下一轮 population；
- 由 finalist 的相同 LP/sizing 预算重新评估。

## 边界

- 不做顺序 CBL 生成，也不把 partial construction 当作 state；这是由 refinement 任务有意决定。
- 动作菜单受 `candidate_pool` 上限约束；这里的“完整”指对当前菜单的全部合法动作，而不是论文级无限动作空间。
- ECBL crossover 不是 B*-tree subtree crossover。
- 当前没有固定/给定轮廓，不直接优化 Generalizable CBL 的轮廓约束目标。
- 训练规模仍远小于论文：本版为 6 个内部题、24 条 episode、8 次 PPO 更新；GoodFloorplan/Hybrid RL+GA/Generalizable 的原始训练规模大几个数量级。


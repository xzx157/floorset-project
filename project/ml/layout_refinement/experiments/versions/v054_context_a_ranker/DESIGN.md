# v054 复用 ContextRanker 的 A-Cost 拓扑排序

本版不定义新网络。候选图、Actor 特征、上下文增强、raw 冲突加权、pairwise/listwise 训练、raw 安全名额和 ContextRanker 检查点全部复用 v024/v029/v032：

- `CrossMenuEnvironment` 生成带 45 维 v3 Actor 特征的 ECBL 拓扑节点；
- `CrossMenuGuide` 和 `graph_rollout` 使用原 v032 的候选图与前沿规则；
- `v029.group_features` 生成原有上下文特征；
- `v032.ContextRanker.fit` 训练 64-32-1 MLP；
- 推理保留 raw 4/5 个安全名额，再给上下文模型 1/2 个名额。

v054 唯一改变的是标签：每个候选拓扑继续实际执行 v020 QP + shape/frame neighborhood（A），用训练分片参考指标计算最终官方 R=1 Cost。根拓扑也执行一次 A，作为不切换拓扑的保护基线。

拓扑搜索预算按预 v020 的最佳固定工作量结果选择：v037/v038 显示 raw beam 的 1024 fast-score 上限优于 256/512；v036 也支持扩大 fast candidate 覆盖。最终采用 1024 raw beam。真实 10 秒预算下的不稳定性另由 v038 记录，不在本版混入。

## 边界

- 训练和验证只使用内部原始分片；公开集不参与。
- 原始 Actor 由 reference-only v2 权重按既有迁移代码扩展为 v3，不新增 Actor 训练。
- A 标签采集是离线成本，不计入单题推理；部署只执行根 A 与被入选拓扑的 A。
- 如果 ContextRanker 仍不能超过 raw/direct，保留负结果，不替换 v040。

# v053 以 A 最终 Cost 为标签的拓扑排序器

## 数据

对受审计训练分片的每个样例：

1. Transformer 只执行 `decode + legalize`；
2. 从同一合法布局生成 ECBL 拓扑候选池，包含 raw top 候选、根拓扑和原始排序区间内的分位候选；
3. 对每个候选实际执行 A（v020 fixed-shape QP + shape/frame neighborhood）；
4. 使用训练分片自带的参考指标计算 A 最终布局的官方 `RuntimeFactor=1` Cost，作为排序标签。

内部验证分片使用相同拓扑生成、候选选择和 A 标签过程，但只在训练完成后评价。官方公开集不进入数据、训练或调参。

## 模型

排序分数以 `log(raw_cost)` 为基线，小型 MLP 只预测残差修正。输入包括快速拓扑快照的 13 维几何/约束特征，以及 raw 排名、相对根拓扑的 raw gap、深度、边界重心和动作来源。网络输出越低表示预期 A Cost 越低。

训练使用同题候选的 pairwise logistic 损失，并惩罚较大残差，避免完全覆盖 raw 基线。训练 epoch 数、学习率和网络宽度固定，不在验证集上挑选检查点。

## 评价

离线指标包括 pairwise accuracy、Spearman、top-1 regret。端到端比较：

- 跳过拓扑，直接对根拓扑执行 A；
- raw-best 拓扑后执行 A；
- ranker top-1/top-2/top-4 拓扑后执行 A；
- oracle 候选。

top-k 最终 Cost 的比较假设实际会执行 k 次 A；报告质量时必须同时考虑这部分计算。候选标签采集属于离线训练成本，不能计入单题推理时间。

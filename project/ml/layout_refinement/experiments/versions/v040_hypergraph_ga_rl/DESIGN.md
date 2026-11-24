# v040 HyperGraph GA + multi-step RL

## 目标

将上一轮关系特征 Q 升级为完整的论文式三层链路：

```text
block/net/constraint hypergraph
  → HyperGCN node/global embedding
  → ECBL GA global population search
  → multi-step GNN actor-critic local refinement
  → raw-protected final sizing
```

目标是让 RL 在合法 ECBL 邻域内做长期局部选择，同时由 GA 负责跨 basin 的全局探索。公开数据不参与训练或调参。

## HyperGraph

每个 block 是图节点。构建三类超边：

- B2B connectivity 中的每个 net；
- Grouping 组；
- MIB 组。

节点静态特征包含面积、固定/预放置、Boundary bit、Grouping/MIB 规模、加权连接度、引脚权重和引脚目标位置。动态特征包含当前布局的长宽、中心、外框相对位置和四侧接触。

编码器使用两层 dense HyperGCN message passing：

```text
node → hyperedge aggregation
hyperedge → node aggregation
residual + SiLU
mean pooling
```

网络同时输出候选动作 logit 和当前状态 value。

## ECBL GA

Individual 保存 `(topology, raw_cost, age, lineage)`。GA 支持：

- 结构化 crossover：保留一个父代的 L/T，将两个父代的真实 block 插入顺序重组，再用 Decoder 拒绝非法子代；
- local/global mutation：原 ECBL swap、turn、grow、shrink，以及远端 swap、relocate；
- tournament selection；
- elitism；
- age limit / death probability；
- 一部分候选由 stock raw beam seed，使 population 不从较差初值开始。

每个子代重新解码，使用输入可得 calibrated raw objective 评分。

## 多步 RL

局部 MDP：

- state：当前合法 ECBL 布局和 hypergraph；
- action：从 raw 前 `rl_raw_window=5` 的合法邻居中选一个；
- transition：ECBL edit + 重新解码；
- reward：`100*log(parent_raw/candidate_raw)`；
- horizon：默认 3 步；
- actor/critic：HyperGraph 网络；
- 更新：监督 warmstart 后使用 clipped PPO/A2C objective。

监督 warmstart 只把 raw 最优候选作为初始化标签；后续由多步 return 学习长期局部策略。

## GA 与 RL 的隔离

为了保证可归因对照：

- GA 与 RL 使用独立 RNG；
- stock/raw GA population 与 `GA+RL` 的 GA 子代保持相同；
- RL 精修结果写入独立 archive，不改变 GA population；
- 最终两者都按 raw 成本选最多 6 个拓扑，再做相同 sizing。

因此 `GA+RL` 相对 `GA raw` 的差异只来自 RL archive candidates。

## 预算

最终 pilot：

- stock raw：512 fast score；
- GA raw：128 seed + GA，约 225 raw evaluations；
- GA+RL：同 GA 路径，额外约 108 个 RL raw evaluations；
- 三种方法最多 7 次 sizing、每次 4 LP，即 28 LP 上限；
- 所有方法使用同一内部题和同一 final sizing 配置。

## 边界

当前 HyperGCN 是轻量 dense 实现，不含完整 HyperGraph Transformer、GA 的 B*-tree 算子和论文规模的训练。结果只证明该工程链路可执行，并用于判断下一步是否值得继续，不宣称达到论文性能。

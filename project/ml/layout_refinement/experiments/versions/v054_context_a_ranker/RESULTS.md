# v054 复用 ContextRanker 的 A-Cost 结果

本版直接复用 v032 的候选图、45 维 Actor 上下文、raw 冲突加权、pairwise + listwise 训练和 raw 安全槽；仅把标签换成候选拓扑执行 A 后的官方 R=1 Cost。拓扑搜索使用预 v020 固定工作量效果最好的 1024 fast-score raw beam。

## 数据

- 训练：23 个可用题组、276 个候选；
- 内部验证：20 个题组、240 个候选；
- 冻结 holdout：另取训练分片新 seed，20 个题组、240 个候选；
- 所有候选均实际执行 A 后得到最终标签；
- 公开验证集未参与。

## 256 fast-score 初步验证

| 方法 | 加权 Cost ↓ | 相对 direct 胜 / 平 / 负 |
|---|---:|---:|
| direct A | 1.161457994 | — |
| raw-best | 1.158508014 | 11 / 5 / 4 |
| context1：raw 5 + ranker 1 | **1.157391083** | 11 / 9 / 0 |
| context2：raw 4 + ranker 2 | 1.157390225 | 11 / 9 / 0 |
| oracle | 1.156750432 | 11 / 9 / 0 |

离线 pairwise accuracy 为 `79.30%`，top-6 recall 为 `90%`。context1 已恢复 oracle 的大部分可用增益。

这一轮使用 256 fast-score，不符合预 v020 最佳拓扑预算选择，只保留为预算对照。

## 1024 fast-score 选择结果

| 方法 | 加权 Cost ↓ | 相对 direct 胜 / 平 / 负 | 相对 direct 改善 |
|---|---:|---:|---:|
| direct A | 1.206616210 | — | — |
| raw-best | 1.202433366 | 11 / 5 / 5 | 0.347% |
| context1 | 1.202380453 | 12 / 9 / 0 | 0.351% |
| context2：raw 4 + ranker 2 | **1.202221951** | **12 / 9 / 0** | **0.364%** |
| oracle | 1.202057308 | 12 / 9 / 0 | 0.378% |

离线 pairwise accuracy `77.79%`、top-1 mean rank `0.2900`、top-6 recall `76.19%`。context2 在 context1 上进一步降低约 `0.000158`，并恢复约 `0.000165` 的剩余 oracle 空间；两种方法均无逐题回退。

## 选择

- 复用 ContextRanker 明显优于 v053 的自建 MLP；
- 选择 `raw4 + context2`：它既是预 v020 数据上表现最好的 context 配置，也在当前 A-Cost holdout 上优于 context1；
- 部署需要执行一次根拓扑 A，再对 raw 4 + ranker 2 的候选执行 A；离线标签采集成本不计入推理；
- 本版是内部验证候选，尚未接入 v040，也未做公开验收。

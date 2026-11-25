# v054 复用 ContextRanker 的 A-Cost 结果

本版直接复用 v032 的候选图、45 维 Actor 上下文、raw 冲突加权、pairwise + listwise 训练和 raw 安全槽；仅把标签换成候选拓扑执行 A 后的官方 R=1 Cost。

## 数据

- 训练：23 个可用题组、276 个候选；
- 内部验证：20 个题组、240 个候选；
- 冻结 holdout：另取训练分片新 seed，20 个题组、240 个候选；
- 所有候选均实际执行 A 后得到最终标签；
- 公开验证集未参与。

## 开发验证

| 方法 | 加权 Cost ↓ | 相对 direct 胜 / 平 / 负 |
|---|---:|---:|
| direct A | 1.161457994 | — |
| raw-best | 1.158508014 | 11 / 5 / 4 |
| context1：raw 5 + ranker 1 | **1.157391083** | 11 / 9 / 0 |
| context2：raw 4 + ranker 2 | 1.157390225 | 11 / 9 / 0 |
| oracle | 1.156750432 | 11 / 9 / 0 |

离线 pairwise accuracy 为 `79.30%`，top-6 recall 为 `90%`。context1 已恢复 oracle 的大部分可用增益。

## 冻结 holdout

| 方法 | 加权 Cost ↓ | 相对 direct 胜 / 平 / 负 | 相对 direct 改善 |
|---|---:|---:|---:|
| direct A | 1.249238361 | — | — |
| raw-best | 1.221216265 | 10 / 3 / 7 | 2.24% |
| context1 | **1.215635395** | **15 / 5 / 0** | **2.69%** |
| context2 | 1.215637727 | 15 / 5 / 0 | 2.69% |
| oracle | 1.215436441 | 15 / 5 / 0 | 2.71% |

离线 pairwise accuracy `78.90%`、top-1 mean rank `0.2364`、top-6 recall `75%`。context1 与 oracle 的加权差只有约 `0.000199`，且没有逐题回退。

## 选择

- 复用 ContextRanker 明显优于 v053 的自建 MLP；
- `context1` 比 `context2` 更简单，两者 holdout 结果几乎相同，因此选择 context1；
- 部署需要执行一次根拓扑 A，再对 raw 5 + ranker 1 中胜出的候选执行 A；离线标签采集成本不计入推理；
- 本版是内部验证候选，尚未接入 v040，也未做公开验收。

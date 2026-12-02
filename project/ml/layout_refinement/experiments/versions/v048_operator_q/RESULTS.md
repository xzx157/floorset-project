# v048 内部评估

## 既有 RL 的瓶颈

| 观察 | 仓库证据 | v048 对应改动 |
|---|---|---|
| 排序发生在候选生成之后，学习能访问的增量有限 | 同一个 raw 搜索缓存里做实际精评，18 个配对仅 2 个在 raw 前六之外获得收益。等快评分预算的长游走也落后于 beam。[v028](../v028_cache_oracle/RESULTS.md) · [v036](https://github.com/xzx157/floorset-project/blob/b036e0d0e45362270e3d5bbb729bf3ed556ee33c/project/ml/layout_refinement/experiments/versions/v036_local_walk/RESULTS.md) | 策略在生成候选前选邻域。当前合法布局保留实际位置与尺寸，局部编辑可直接利用空隙和共边。 |
| 终局奖励稀疏，raw 排序和精评收益的对应关系有限 | v022 的 24 个图只有 1 个非零奖励。v043 的熵已稳定，24 个终局奖励仍有 16 个为零。v033 优化了离线排序，闭环接管搜索仍回退。[v022](../v022_structural_actor_ppo/RESULTS.md) · [v033](../v033_replay_q/RESULTS.md) · [v043](../v043_action_attention_refinement/RESULTS.md) | 按每步实际矩形的几何与软约束评分。训练对同一访问状态试算各可用算子，并复用其转移。 |
| 学习成本和起点分布影响闭环比较 | v047 的 proposal 争用 GA 快评预算，六题加权 Cost 为 1.370184，匹配 GA 为 1.366268。该实验从扰动参考布局开始。[v047](../v047_rl_proposal_ga/RESULTS.md) | 训练和评估统一从 GroupFlow 开始。把学习、启发式调度和旧搜索分开对照，记录各自的真实工作量。 |

## 训练

12 个规模各采样 8 个内部训练布局，每个合法起点最多 36 个搜索步骤。在访问过的 3,201 个状态上记录 17,025 个可用算子转移，其中 4,097 个（24.1%）降低实际矩形的输入代理能量。拟合过程采用 5 轮 Bellman 更新、每轮 35 个 epoch、折扣 0.8。首轮模型是一步控制。[训练摘要](runs/20261125_training/summary.json)

使用同一回放的实际布局分量与内部训练标签中的参考尺度，重算官方 R=1 的对数代价差。重算奖励和输入代理奖励的相关系数为 0.9957，正奖励的分支数一致。估计尺度仍会影响具体搜索轨迹；在这批几何转移上，更换奖励目标的收益有限。[重标奖励摘要](runs/20261125_relabel/summary.json)

## 同初值对照

两组各 36 个不同的原始内部验证实例。第一组的模块规模与训练覆盖一致，第二组的 12 个规模均未用于本版训练。所有方案共用各题 GroupFlow 起点。直接矩形方法共用初始 4 次 LP 上限、36 次算子调用上限、2400 次候选尝试上限。实际 LP 平均 3.64 次，算子选择会改变实际候选数。旧 raw 配置为 256 次快评分、28 次 LP 上限。v047 使用归档的 raw-safe 策略和 finalist selector，在第一组可比。[第一组摘要](runs/20261125_internal_36/summary.json) · [第二组摘要](runs/20261125_unseen_scales_36/summary.json)

| 方法 | 第一组加权 Cost ↓ | 第二组加权 Cost ↓ | 72 题加权 Cost ↓ | 72 题普通均值 ↓ |
|---|---:|---:|---:|---:|
| GroupFlow 初值 | 4.689109 | 4.150547 | 4.410716 | 3.715737 |
| 旧 ECBL raw 搜索 | 4.357265 | 3.890404 | 4.115936 | 3.443683 |
| v047 GA 提案 | 4.454737 | — | — | — |
| 轮换矩形邻域 | 4.042189 | 3.708623 | 3.869763 | 3.303784 |
| 在线自适应矩形邻域 | 4.034246 | **3.591702** | 3.805487 | **3.267499** |
| 一步价值模型 | 4.137876 | 3.663715 | 3.892774 | 3.285708 |
| v048 多步 Q | **3.998619** | 3.618127 | **3.801935** | 3.269020 |
| 一步价值、训练参考奖励 | — | 3.648330 | — | — |
| 多步 Q、训练参考奖励 | — | 3.596552 | — | — |

- 相对旧 raw，v048 的 72 题加权 Cost 降低 **7.63%**，56 胜、16 负。第一组相对 v047 降低 **10.24%**，28 胜、8 负。所有新布局均通过硬检查。
- 在同几何接口和预算下，多步 Q 相对一步模型降低 **2.33%**，相对轮换降低 **1.75%**。相对在线自适应仅降低 **0.09%**，43 胜、29 负，两组加权结论方向相反。以规模为层重复抽取样例 10,000 次，该相对差的 95% 自举区间约为 **−1.22% 至 +1.33%**。直接矩形邻域贡献了主要收益，多步训练的收益在一步模型对照中更清晰。
- 第一组 Q 平均尝试 2078 个几何候选，完整 solve 均值 1.460 秒。旧 raw 完整 solve 均值 2.806 秒，实际 28 LP。第二组完整 solve 中位数为 1.102 秒和 2.240 秒。第二组旧 raw 的一题出现 700.392 秒搜索异常且提前结束，单题复核为 0.928 秒、完成全部 28 LP，前后官方分一致。[计时复核](runs/20261125_runtime_recheck/summary.json)
- 第一组从 GroupFlow 到 v048，未加权边界违反数由 460 降至 376，Grouping 由 62 降至 48，MIB 由 151 降至 149。当前软约束的改进主要来自边界落位和分组贴边。

冻结选择见 [SELECTION.json](SELECTION.json)。官方公开结果在 [v038](../../../../initial_placement/experiments/versions/v038_operator_q/RESULTS.md) 记录。内部与公开 Cost 均按官方本地 R=1 计算。

## 复现

从仓库根目录运行。命令需要受审计的内部原始分片和已有 v013 输入参考模型。本地 `checkpoints/` 保存权重和回放，`runs/` 保存实验摘要及本地完整评分。

```powershell
$python = './project/.venv/Scripts/python.exe'
$v = 'project/ml/layout_refinement/experiments/versions/v048_operator_q'
$module = 'project.ml.layout_refinement.experiments.versions.v048_operator_q'
$env:OPENBLAS_NUM_THREADS = '2'
& $python -B -X utf8 -m "${module}.train" --output "$v/checkpoints/operator_q_20261125"
& $python -B -X utf8 -m "${module}.train" --replay "$v/checkpoints/operator_q_20261125" --output "$v/checkpoints/official_q_20261125"
& $python -B -X utf8 -m "${module}.audit" --checkpoint-dir "$v/checkpoints/operator_q_20261125" --per-scale 3 --output "$v/runs/<新的第一组运行>"
& $python -B -X utf8 -m "${module}.audit" --checkpoint-dir "$v/checkpoints/operator_q_20261125" --official-checkpoint-dir "$v/checkpoints/official_q_20261125" --scales 24 34 45 55 65 75 85 95 105 111 116 119 --per-scale 3 --seed 2026112503 --methods cycle adaptive myopic q myopic_official q_official stock_raw --output "$v/runs/<新的第二组运行>"
```

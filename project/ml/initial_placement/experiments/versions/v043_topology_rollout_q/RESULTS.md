# v043 终局回报拓扑调度对照

先用 v041 和 v042 取得同预算官方百题基线。v056 从 Transformer 合法化后的布局训练分支终局优势，内部校准选择全程 raw。独立内部 48 题上，无门槛的 v056 在 27 题展开浅层节点，和 raw 逐题全平。旧 Q 输两题，直接快速 A 和自适应前沿的加权 Cost 分别为 1.153975769 和 1.152850836，raw 为 1.152849191。[训练和内部配对](../../../../layout_refinement/experiments/versions/v056_topology_rollout_q/RESULTS.md) · [公开验证前冻结](SELECTION.json)

## 同机官方公开 100 题

同一 CPU、两线程、种子 20261011 和同一评测对比组。均为官方本地 R=1 加权 Cost，100/100 硬合法且保存坐标重评分一致。时间是各次完整 solve 的实测合计。各入口独立求解，限时几何优化会带来起点和终局的波动。

| 方法 | 加权 Cost ↓ | 完整 solve 秒数 |
| --- | --- | --- |
| [v039 完整 v020 + 矩形算子 Q](../v039_v020_operator_q/runs/v039_v020_operator_q__my_optimizer__cases_all100__20261125_224259_656745_seed20261011/summary.json) | 1.034086964 | 99.815 |
| [v040 接触修复，复测](../v040_v020_contacts/RESULTS.md) | 1.034453087 | 114.785 |
| [v040 接触修复，首跑](../v040_v020_contacts/RESULTS.md) | 1.035522068 | 250.587 |
| [v020 完整几何，同机复测](../v020_refined_reference/runs/v020_refined_reference__my_optimizer__cases_all100__20261126_021123_735885_seed20261011/summary.json) | 1.036865519 | 131.394 |
| [v042 raw 拓扑 + 快速 A](../v042_topology_a_raw/RESULTS.md) | 1.041566908 | 261.102 |
| [v043 新 Q 校准为 raw + 快速 A](runs/v043_topology_rollout_q__my_optimizer__cases_all100__20261126_021538_765403_seed20261011/summary.json) | 1.041825341 | 291.033 |
| [v041 旧拓扑 Q + 快速 A](../v041_topology_a_q/RESULTS.md) | 1.041878252 | 330.174 |
| [v038 GroupFlow + 矩形算子 Q](../v038_operator_q/RESULTS.md) | 3.186829735 | 117.625 |
| [传统 v003 GroupFlow + 尺寸搜索](../../../../../traditional/experiments/versions/v003_groupflow_sizing/runs/v003_groupflow_sizing__my_optimizer__cases_all100__20261125_201715_906519_seed20261011/summary.json) | 3.290175932 | 182.677 |
| [传统 v002 GroupFlow](../../../../../traditional/experiments/versions/v002_groupflow/runs/v002_groupflow__my_optimizer__cases_all100__20261123_011909_624006_seed20261011/summary.json) | 3.810434690 | 103.399 |

v020 对单个布局使用 0.0008n 的 QP 和 0.006n 的形状时间因子。v041 至 v043 对原布局和最多三个候选使用较短的单次 A，两个因子分别为 0.0004n 和 0.0015n。官方结果比较完整求解流程，内部配对才共享合法化起点和 A 输出。raw 相对直接快速 A 确有小幅收益，完整 v020 同机复测的 Cost 和实测时间均优于这次 raw 拓扑流程。

v042 和 v043 都执行 raw 调度。各完成 9,467 次快评、19,807 次拓扑试探和 358 次 A，14 题回退到原布局 A。两次独立运行之间的 Cost 相差 0.0248%，已接近旧 Q 与 v042 的 0.0299% 差距。v043 相对旧 Q 在公开独立运行中的 0.0051% 分差处于这次复测波动的量级。调度差异以同起点内部配对为准。

GA 的旧实验使用另一批内部题和预算。v047 的六题中，stock、匹配 proposal 预算的 GA、GA 加 RL proposal 分别为 1.363599、1.366268、1.370184。v054 在另一组 21 题上用 1024 次快评和离线复排取得 1.202222。两项暂无同口径官方百题记录。[GA 内部对照](../../../../layout_refinement/experiments/versions/v047_rl_proposal_ga/RESULTS.md) · [v054 内部复排](../../../../layout_refinement/experiments/versions/v054_context_a_ranker/RESULTS.md)

```powershell
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
& ./project/.venv/Scripts/python.exe -B -X utf8 project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v043_topology_rollout_q/my_optimizer.py --all --require-feasible
```

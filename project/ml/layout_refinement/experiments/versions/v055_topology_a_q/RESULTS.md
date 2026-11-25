# v055 合法化后拓扑调度结果

训练采样 12 个规模各 4 道内部训练题。每条轨迹从冻结 v020 Transformer 刚完成合法化的布局开始，记录矩形指纹。反事实回报来自当前搜索前缀的实际 A 输出和部署择优规则，按真实本地 R=1 Cost 计算对数差。48 题有 6 题回退到直接 A，实际采集 223 条转移，21 条正回报，7 条负回报。有效展开覆盖了 raw 优先的 168 次和浅层优先的 55 次。贴边与分组优先在这批可用状态里与 raw 优先选了同一个父节点，最终用原回放重新拟合，屏蔽未覆盖动作。[训练摘要](runs/20261126_training/summary.json)

拟合使用四轮 Bellman 更新和折扣 0.8。首轮即同回放的一步模型。默认预算 4 次拓扑展开，最多 112 个新拓扑快评，选 3 个不同布局加原布局做快速 A。所有评估的原布局和入围候选使用实际输入几何检查及参考无关质量上界。内部同题共用完全相同的合法化起点和重复候选的 A 结果，各方法按自己的实际调用数累计工作量并计入相应 A 耗时。

## 内部同初值对照

两组各 24 题，均取自受审计的内部验证集。第二组的规模未用于本版 Q 训练。每种方法均 48/48 硬合法。表中的方法平均秒数按题计入共同合法化耗时、实际拓扑搜索耗时及各自的 A 工作量。[第一组](runs/20261126_internal_24/summary.json) · [第二组](runs/20261126_unseen_24/summary.json)

| 方法 | 训练覆盖规模 Cost ↓ | 未见规模 Cost ↓ | 合并 Cost ↓ | A 调用总数 | 计入完整求解秒数 / 题 |
|---|---:|---:|---:|---:|---:|
| 直接 A | 1.140097619 | 1.458179841 | 1.304520157 | 48 | 2.179 |
| raw 前沿 + A | 1.137523310 | **1.426590655** | **1.286947526** | 180 | 3.926 |
| 自适应前沿 + A | **1.137521924** | 1.427498770 | 1.287416278 | 180 | 3.936 |
| 一步模型 + A | 1.137535940 | 1.429293418 | 1.288350735 | 180 | 3.928 |
| 多步 Q + A | 1.137535940 | 1.429293418 | 1.288350735 | 180 | 3.935 |

raw 前沿相对直接 A 的合并加权 Cost 降低 1.35%，18 胜、30 平。多步 Q 相对 raw 为 1 胜、44 平、3 负，加权 Cost 高 0.109%。四个搜索组各完成 176 次扩展，实际快评分别为 4,834、4,832、4,831 和 4,831 次。四题的 ECBL 编码与预放置锚点不相容，均走直接 A 并计入结果。

多步 Q 在 16 题改变了 raw 的入围集。四轮与首轮拟合得出的系数不同，48 道内部验证题上却选择了完全相同的展开序列。有限预算内，拓扑候选对 A 有增量收益，多步 Q 调度在当前两个已训练动作上没有超过 raw。v041 保留为冻结 Q 的完整实验入口。[入口](../../../../initial_placement/experiments/versions/v041_topology_a_q/DESIGN.md)

## 复现

```powershell
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
$python = './project/.venv/Scripts/python.exe'
$base = 'project/ml/layout_refinement/experiments/versions/v055_topology_a_q'
$module = 'project.ml.layout_refinement.experiments.versions.v055_topology_a_q'
$run = Get-Date -Format 'yyyyMMdd_HHmmss'
& $python -B -X utf8 -m "$module.train" --output "$base/checkpoints/$run"
& $python -B -X utf8 -m "$module.audit" --models "$base/checkpoints/$run" --output "$base/runs/internal24_$run/summary.json"
& $python -B -X utf8 -m "$module.audit" --models "$base/checkpoints/$run" --scales 24 34 45 55 65 75 85 95 105 111 116 119 --seed 2026112603 --output "$base/runs/unseen24_$run/summary.json"
```

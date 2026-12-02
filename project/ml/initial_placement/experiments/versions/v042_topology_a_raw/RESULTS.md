# v042 同预算 raw 官方验证

按 CPU 两线程、种子 20261011 顺序运行全部 100 道官方公开验证题。和 v041 共用 Transformer 权重、拓扑与几何预算，比较键一致。两组均 100/100 硬合法，保存的坐标重评分一致。Cost 使用官方本地 R=1 口径。[raw 逐题摘要](runs/v042_topology_a_raw__my_optimizer__cases_all100__20261126_015340_788879_seed20261011/summary.json) · [旧 Q 逐题摘要](../v041_topology_a_q/runs/v041_topology_a_q__my_optimizer__cases_all100__20261126_014520_085618_seed20261011/summary.json)

| 方法 | 加权 Cost ↓ | 拓扑快评 | A 调用 | 完整 solve 秒数 |
| --- | --- | --- | --- | --- |
| 旧多步 Q + A | 1.041878252 | 9,465 | 358 | 330.174 |
| raw + A | 1.041566908 | 9,467 | 358 | 261.102 |

旧 Q 较 raw 为 13 胜、47 平、40 负，Cost 高 0.0299%。两者各有 14 题因预放置锚点编码失败而使用原布局 A。两次独立运行的 CPU 实测时间有波动。30 道采用相同展开序列的题中，有 15 道仍出现 Cost 差异，其中 97 号的差异对总分影响最大。判断调度本身的影响需结合共享起点与 A 结果的内部配对。

```powershell
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
& ./project/.venv/Scripts/python.exe -B -X utf8 project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v042_topology_a_raw/my_optimizer.py --all --require-feasible
```

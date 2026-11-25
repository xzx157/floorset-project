# v041 合法化后拓扑 Q 验收

完整流程使用发布的 v020 权重生成 Transformer 布局并完成合法化，由 v055 调度 ECBL 拓扑展开，再用 v020 的 QP 和形状精修 A 评估原布局与最多三个拓扑候选。A 接收原始神经矩形以估计其参考尺度，终局按真实矩形的硬合法性和质量倍率验收。[设计](DESIGN.md) · [冻结记录](SELECTION.json)

同合法化初值的 48 道内部验证题全部硬合法。raw 搜索加 A 的本地加权 Cost 为 1.286947526，直接 A 为 1.304520157，多步 Q 为 1.288350735。四个拓扑方法各执行 180 次 A。Q 作为独立实验入口验收。[训练和同预算对照](../../../../layout_refinement/experiments/versions/v055_topology_a_q/RESULTS.md)

## 官方公开验证

冻结后在 CPU 两线程运行 0、49、99 号用例。全部 3/3 硬合法且坐标重评分一致，R=1 加权 Cost 为 **1.036568915**，完整 solve 合计 **11.455 秒**。0 和 49 号各完成 112 次拓扑快评和四次 A，最后保留原布局 A。99 号出现预放置锚点编码冲突，直接执行原布局 A。三题验收覆盖完整工作流与编码回退。仓库 321 项回归测试全部通过。[官方验收摘要](runs/v041_topology_a_q__my_optimizer__cases_0-49-99__20261126_013120_715934_seed20261011/summary.json)

改进调度前用冻结 v041 补测全部 100 题，R=1 加权 Cost 为 **1.041878252**，100/100 硬合法且重评分一致，完整 solve 合计 **330.174 秒**。同预算 raw 的 Cost 为 **1.041566908**，旧 Q 高 0.0299%。两组各调用 A 358 次。[v041 官方 100 题摘要](runs/v041_topology_a_q__my_optimizer__cases_all100__20261126_014520_085618_seed20261011/summary.json) · [raw 对照](../v042_topology_a_raw/RESULTS.md)

```powershell
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
& ./project/.venv/Scripts/python.exe -B -X utf8 project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v041_topology_a_q/my_optimizer.py --case-ids 0 49 99 --require-feasible
```

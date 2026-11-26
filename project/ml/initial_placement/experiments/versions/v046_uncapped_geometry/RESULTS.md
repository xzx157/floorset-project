# v046 无时限直接 A 官方百题

Transformer 合法化后直接运行一次几何 A。位置 QP 和八个形状模式采用固定迭代上限，几何阶段无墙钟截止。v046 与原版 v020 共用检查点和合法化器。在同一台 CPU 上各自从头求解，顺序运行，均使用两线程和种子 20261011。官方公开验证集用于冻结后的验收。[设计](DESIGN.md) · [冻结配置](SELECTION.json)

| 方法 | 本地加权 Cost（R=1）↓ | 硬合法 | 完整 solve 合计秒数 | 几何 A 秒数 | 形状模式尝试数 |
| --- | --- | --- | --- | --- | --- |
| v046 无时限直接 A | **1.027628816** | 100/100 | 356.367 | 201.603 | 800 |
| v020 原版限时复跑 | 1.037181447 | 100/100 | 172.930 | 59.110 | 302 |
| v045 限时完整 A（归档） | 1.034169804 | 100/100 | 91.837 | — | — |
| v039 完整 A 后接多步 Q（归档） | 1.034086964 | 100/100 | 99.815 | — | — |

本轮两版输出坐标均非负，保存坐标重评分与原始评分一致。v046 共调用 388 次位置 QP，接受 411 次形状改进，未触发合法化回退。完整 solve 时间包含推理、合法化和几何优化，v046 初始化另用 1.623 秒。原版 v020 的墙钟截止会随运行负载改变实际尝试数，本轮合计 302 个形状模式，之前同机归档合计 631 个。[v046 逐题报告](runs/v046_uncapped_geometry__my_optimizer__cases_all100__20261126_091438_414803_seed20261011/summary.json) · [v020 本轮逐题报告](../v020_refined_reference/runs/v020_refined_reference__my_optimizer__cases_all100__20261126_092253_515085_seed20261011/summary.json)

相对本轮 v020，v046 加权 Cost 降低 **0.9210%**，完整 solve 用时为 **2.06 倍**。逐题 **84 题改善、13 题持平、3 题回退**，绝对差不超过 1e-9 计为持平。110 模块的第 89 题从 **1.223112** 降到 **1.049883**，贴边违反由 3 降到 1，分组违反由 2 降到 0，贡献约 63% 的总加权降幅。相对同机归档的 v045 和 v039，本地加权 Cost 分别降低 0.6325% 和 0.6245%。[v046 官方诊断](runs/v046_uncapped_geometry__my_optimizer__cases_all100__20261126_091438_414803_seed20261011/diagnostics.json) · [v020 官方诊断](../v020_refined_reference/runs/v020_refined_reference__my_optimizer__cases_all100__20261126_092253_515085_seed20261011/diagnostics.json) · [v045 归档](../v045_measured_geometry_budget/RESULTS.md) · [v039 归档](../v039_v020_operator_q/RESULTS.md)

## 复现

```powershell
$env:FLOORSET_DEVICE = 'cpu'
$python = './project/.venv/Scripts/python.exe'
$versions = 'project/ml/initial_placement/experiments/versions'
& $python -B -X utf8 project/scripts/test_optimizer.py --optimizer "$versions/v046_uncapped_geometry/my_optimizer.py" --all --threads 2 --seed 20261011 --require-feasible
& $python -B -X utf8 project/scripts/test_optimizer.py --optimizer "$versions/v020_refined_reference/my_optimizer.py" --all --threads 2 --seed 20261011 --require-feasible
```

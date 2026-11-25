# v038 官方公开验收

在内部验证选定策略后冻结预算、源码和权重。v037 入口在导入检查时退出，v038 更正模块引用后通过合成接口检查，再由统一 `test_optimizer.py` 进行官方公开评估。Windows 本机 CPU，两线程，种子 20261011。下表 Cost 使用官方本地 RuntimeFactor=1。

## 全部 100 题

| 求解器 | 硬合法 / 坐标重评分一致 | 加权 Cost ↓ | 普通均值 ↓ | 完整 solve 合计 ↓ | 中位 / P95 |
|---|---:|---:|---:|---:|---:|
| 传统 v003 GroupFlow + 固定拓扑尺寸搜索 | 100/100 / 100/100 | 3.290176 | 2.528644 | 182.677 秒 | 1.458 / 4.565 秒 |
| v038 GroupFlow + v048 多步 Q | 100/100 / 100/100 | **3.186830** | **2.521022** | **117.625 秒** | **0.844 / 2.930 秒** |

两版所有坐标均非负。v038 的加权 Cost 降低 **3.14%**，完整 solve 合计减少 **35.61%**，每题用时均减少。质量为 **36 胜、64 负**。91 至 120 模块这组贡献了主要加权收益，该组加权 Cost 从 3.358694 降至 3.245847。加权软违反率由 0.3062 降至 0.2425，同时加权 HPWL gap 从 0.8518 增至 1.0014，面积 gap 从 0.6442 增至 0.9030。当前几何搜索的主要取舍发生在软约束与线长、面积之间。[v038 原始摘要](runs/v038_operator_q__my_optimizer__cases_all100__20261125_201446_200203_seed20261011/summary.json) · [传统 v003 同机摘要](../../../../../traditional/experiments/versions/v003_groupflow_sizing/runs/v003_groupflow_sizing__my_optimizer__cases_all100__20261125_201715_906519_seed20261011/summary.json)

独立进程使用已有 Numba 编译缓存时，v038 构造、加载权重及 warm-up 耗时 0.236 秒，完整 solve 计时从接收输入到返回矩形，包含 GroupFlow 初始化布局和全部几何搜索。正式比赛使用逐例跨提交时间中位数。

## 基本样例对比

| 求解器 | 0 号 Cost | 49 号 Cost | 99 号 Cost | 3 题加权 Cost ↓ | 完整 solve 合计 ↓ |
|---|---:|---:|---:|---:|---:|
| v003 传统 | 1.678779 | 2.715153 | 4.047255 | 4.026313 | 7.213 秒 |
| v032 旧拓扑与后置预测 | 1.529496 | **2.478911** | **3.684298** | **3.665346** | 27.682 秒 |
| v038 算子 Q | **1.427505** | 2.887789 | 3.692799 | 3.679929 | **4.874 秒** |

所有版本 3/3 通过硬合法、非负及坐标重评分。v038 相对 v032 的三题加权 Cost 高 0.40%，完整 solve 用时为其约 17.6%。与 v032 的比较限于这三个用例。当时本机缺少 v020 Transformer 检查点，之后从 Release 安装并在 v039 验证迁移。[v038 示例摘要](runs/v038_operator_q__my_optimizer__cases_0-49-99__20261125_201348_642330_seed20261011/summary.json) · [v032 同机摘要](../v032_deferred_quality/runs/v032_deferred_quality__my_optimizer__cases_0-49-99__20261125_201411_421633_seed20261011/summary.json) · [v003 示例摘要](../../../../../traditional/experiments/versions/v003_groupflow_sizing/runs/v003_groupflow_sizing__my_optimizer__cases_0-49-99__20261125_201359_072459_seed20261011/summary.json) · [v039 迁移结果](../v039_v020_operator_q/RESULTS.md)

回归套件通过 308 项，覆盖新算子硬约束、实际几何评分、预算、动作掩码和重标奖励。内部学习消融、训练权重生成及冻结细节见 [v048 内部结果](../../../../layout_refinement/experiments/versions/v048_operator_q/RESULTS.md) 和 [入口冻结记录](SELECTION.json)。

```powershell
& ./project/.venv/Scripts/python.exe -B -X utf8 project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v038_operator_q/my_optimizer.py --all --require-feasible
```

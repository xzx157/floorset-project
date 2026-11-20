> 2026-11-20：本版本已整体迁至 project/traditional/experiments/versions/。算法和历史 runs 字节未改；下列命令按仓库根目录更新，历史 JSON 中的路径仍按原实验保留。

# v000_baseline：官方 B*-tree + 模拟退火

## 设计目标

保存未修改的官方基线，作为后续版本在接口、合法率、质量和运行时间上的对照。

## 算法与参数

`my_optimizer.py` 与官方 `optimizer_template.py` 逐字节一致。用 B*-tree 表示相对位置，解码得到矩形坐标，再通过模拟退火进行旋转和删除再插入。

- 自由模块从等面积正方形开始；固定模块读取已知宽高。
- 初始温度 100，终止温度 1，降温率 0.9，每个温度尝试 20 次。
- 搜索代价：模块间 HPWL + 引脚到模块 HPWL + 0.01 × 包围盒面积。
- 不新增模型、训练、约束修复或并行搜索。

## 相对上一版本的变化

这是版本管理的起点，没有上一算法版本。此次新增归档工具不改变求解代码和官方评分逻辑。

## 验证计划与局限

默认样例按 0、49、99 顺序运行，种子 20261011，2 个计算线程，1 个算子间线程；快速检查用样例 0。

已知局限：官方模板未完整保护固定尺寸和预放置条件，也未完整处理 MIB、分组和边界约束。流程通过不代表布局合法。不合法时成本均为 10，不能仅据成本判断改进效果。

## 结果与后续判断

每次测试的具体条件和结果见 `project/traditional/experiments/versions/v000_baseline/runs/`，总索引见 `project/traditional/experiments/INDEX.md`。后续优先修复硬约束，再评估质量和耗时。

## 完整公开验证集测试：2026-10-11

从仓库根目录执行，保留官方参数和默认结果快照：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 project/scripts/test_optimizer.py --optimizer project/traditional/experiments/versions/v000_baseline/my_optimizer.py --all --threads 2 --seed 20261011 --require-feasible --note 'Complete official-template control; distinguish dataset reference metrics from optimizer baseline'
```

结果见 [summary.json](runs/v000_baseline__my_optimizer__cases_all100__20261011_195647_976899_seed20261011/summary.json)、[diagnostics.json](runs/v000_baseline__my_optimizer__cases_all100__20261011_195647_976899_seed20261011/diagnostics.json) 和同目录 config.json。完整坐标、原始评分、重评分和日志保存在同目录本地文件中。

100 个用例 ID 0～99 全部求解、输出检查、保存并重评分一致，流程通过。**合法数为 0/100**，因此 `--require-feasible` 验收失败，summary 记录退出码 2；不是导入或求解异常。

| 指标 | v000 官方模板 |
|---|---|
| 官方加权总成本 / 普通平均成本 | 10 / 10 |
| 求解合计秒数 | 1576.223832 |
| 单例求解中位数 / 最大秒数 | 9.602351 / 94.104948 |
| 含检查、评分、诊断的脚本总秒数 | 1593.347794，约 26.6 分钟 |
| 重叠 / 自由模块面积违反总数 | 0 / 0 |
| 固定尺寸及预放置硬约束违反模块总数 | 574，涉及全部 100 例 |
| 边界 / 分组 / MIB 软约束违反总数 | 2253 / 1426 / 64 |

算法 SHA-256 为 `24bb34ad4935a671c23abee33de7780956212787de57a9652fce66c41de638e3`，与官方 optimizer_template.py 逐字节一致。模板读取了固定宽高，但搜索仍允许旋转固定模块，并通过 B*-tree 重新决定位置，未保护预放置坐标；本次按原样测试，没有修复、提前终止或缩短预算。

与 v001/v002 全量记录的对比组同为 `2b08d20aab6bd98db05c1ba7210d570024e96a7a33bbfe24e43e95fc0ebee70b`，200 个数据文件、共享官方程序、测试脚本及环境指纹一致，种子和线程相同。各算法的搜索预算仍按各自设计，非同预算消融实验。三版 300 个单例成本、三个总分已独立复算一致。

评分使用的 `baseline_metrics` 是数据标签中的参考线长和面积。v000 的 10 分全部来自硬约束罚分。修改算法应建立新版本，保留本版代码和结果。[评测结果说明](../../../../GUIDE.md#阅读评测结果)

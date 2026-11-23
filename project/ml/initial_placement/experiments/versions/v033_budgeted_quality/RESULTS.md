# v033 预算条件预测实验

已实现初值最多 4 LP、25% 时间限额、后续 1/2/4/8/16 计划 LP 档位及预算条件入围预测。PPO Actor 仍为 v010；新增的是 62 维监督质量模型。训练与验证分别为 480/240 个完整前缀，同题候选及所有前缀保持同组。

六道内部验证题 × 双种子 × 两次重复的独立限时对照，原 v032 / 新原始分调度 / 新预算预测 Cost 为 3.403568 / 3.444415 / 3.445253，新预测回退 1.225%。初值变快、总阶段时间变短，但完整质量未改善，所以在公开验收前冻结为实验入口，保留 v032 为 PPO 研究推荐。不能因公开基本三例成绩不同而反过来选择配置。

87 项组件及回归检查通过。官方公开验证集 0/49/99 用统一入口验收，3/3 硬合法、3/3 保存坐标重评分一致。加权官方本地 R=1 Cost 3.698851，非比赛榜单成绩。完整 solve 时间分别为 2.280/5.193/13.388 秒，包含 GroupFlow 与第二阶段；模型初始化另列。

```powershell
.\project\.venv\Scripts\python.exe -B -X utf8 project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v033_budgeted_quality/my_optimizer.py --case-ids 0 49 99 --threads 2 --require-feasible
```

[完整对照与局限](../../../../layout_refinement/experiments/versions/v016_work_control/RESULTS.md) · [公开前采用记录](../../../../layout_refinement/experiments/versions/v016_work_control/SELECTION.json) · [验收摘要](runs/v033_budgeted_quality__my_optimizer__cases_0-49-99__20261123_235851_125938_seed20261011/summary.json)。代码、权重、预算及评分目标未根据公开结果修改；完整坐标、日志、LP 数据与权重保存在本地。

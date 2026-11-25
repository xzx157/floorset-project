# GroupFlow + 搜索后优化质量排序

使用 [v015](../../../../layout_refinement/experiments/versions/v015_deferred_quality/DESIGN.md)：原始校准分与冻结 Actor 生成拓扑图，搜索后才用有界树为最多 24 个不同几何候选排序，六个入围者保留一个原始最佳并优先精评。参考模型、树模型、尺寸/几何目标及 10 秒预算均沿用此前冻结配置。

目标是避免质量预测改变候选分布并被搜索反复利用，而非重新拟合验证数据。只复用 4000 个训练参考样本与 288 个真实优化训练候选，全部公开数据保持隔离。`CHECKPOINTS.json` 声明 Actor、参考模型与树模型的本地路径。

完整内部对照后冻结，以 `project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v032_deferred_quality/my_optimizer.py --case-ids 0 49 99 --threads 2 --require-feasible` 验收公开基本接口、合法性与保存坐标重评分，不反馈修改算法或模型。

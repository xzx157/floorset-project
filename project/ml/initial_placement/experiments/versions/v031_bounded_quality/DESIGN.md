# GroupFlow + 校准目标与有界优化后预测

本版使用 [v014](../../../../layout_refinement/experiments/versions/v014_bounded_quality/DESIGN.md)，保留 v013 的固定预测参考、统一 gap 成本、硬检查与尺寸优化；只将拓扑质量模型改为输出在训练目标范围内的树集成。超参数、预测混合系数及分歧惩罚均按完整内部训练题留出选择，不使用公开标签。

第一阶段仍是 GroupFlow，Actor、参考模型和树模型分别由 `CHECKPOINTS.json` 指向本地冻结权重。64 候选、最多 4096 个新编码、初始保底与至多六个入围精评及软 10 秒二阶段预算均不变。

最终选择来自实际矩形的统一成本，预测只是计算分配先验；参考模型与树集成仍存在误差，不能将输出有界等同于质量保证。完整内部对照后冻结配置，再用 `project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v031_bounded_quality/my_optimizer.py --case-ids 0 49 99 --threads 2 --require-feasible` 进行统一公开基本验收，结果不反馈调参。

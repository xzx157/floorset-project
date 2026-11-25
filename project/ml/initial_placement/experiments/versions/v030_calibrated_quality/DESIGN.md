# GroupFlow + 统一质量目标与优化后预测

本版官方入口使用 [v013](../../../../layout_refinement/experiments/versions/v013_calibrated_quality/DESIGN.md)。同题只从允许输入预测一次参考线长与面积，尺寸快筛、固定 room 几何候选、尺寸候选与最终选择采用同一官方 R=1 gap 形式。拓扑前沿质量通道采用校准原始评分；原 v010 Actor 保留为先验。

`CHECKPOINTS.json` 分别声明 Actor、参考尺度模型的本地路径。参考模型仅在受审计内部训练数据拟合，完整分片分组作训练内超参数选择；内部验证与公开验收不更新模型。内部完整对照中，统一目标的 Cost 4.485326 优于启用原优化后回归预测的 4.682104，因此本入口在公开验收前固定 `use_prediction=False`。回归模型及其失败观察保留在 v013；有界树预测单独由 v014/v031 检验。

沿用 64 候选、最多 4096 个新编码快分、初始保底与至多六个入围拓扑精评，二阶段为软 10 秒预算。预计参考不是官方隐藏真值，目标一致性与实际预测误差分别检验，不能宣称所有样例都不会回退。

代码、模型与配置冻结后以 `project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v030_calibrated_quality/my_optimizer.py --case-ids 0 49 99 --threads 2 --require-feasible` 作官方公开验证集的基本接口与合法性验收，结果留在本版本 `runs/`，不反馈调参。

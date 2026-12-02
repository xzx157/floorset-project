# v038 GroupFlow + 几何邻域 Q-learning

v037 在官方接口预检中因参考模型模块名写成 `model` 导入失败。v038 使用 `models.Regressor` 接入冻结的 v048 算子调度。公开用例在接口预检通过后评估。

统一入口向 v048 提供与 v032 同来源的 GroupFlow 合法初值。v048 先尝试固定 room LP，再用 Q 调度实际矩形邻域。搜索设计、训练奖励、候选预算及对照见 [v048 设计](../../../../layout_refinement/experiments/versions/v048_operator_q/DESIGN.md) 和 [内部结果](../../../../layout_refinement/experiments/versions/v048_operator_q/RESULTS.md)。

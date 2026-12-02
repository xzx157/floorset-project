# v037 GroupFlow + 几何邻域 Q-learning

统一评测入口向 v048 提供与 v032 相同来源的合法 GroupFlow 初值。v048 先尝试固定 room LP，再由 Q 调度实际矩形邻域。训练、候选动作、比较口径和限制见 [v048 设计](../../../../layout_refinement/experiments/versions/v048_operator_q/DESIGN.md)。冻结的检查点及预算用于公开验收。

本入口在官方模块加载阶段因参考模型导入路径错误退出，已归档接口检查结果。可评估的入口见 [v038](../v038_operator_q/DESIGN.md)。

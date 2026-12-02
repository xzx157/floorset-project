# v039 使用 v020 初值的算子 Q

以 v020 的合法布局为起点，测试在 GroupFlow 初值上训练的 v048 策略能否迁移到更强的第一阶段。v020 沿用原第 10 轮 Transformer 权重及其几何精修。第二阶段沿用 v048 的 Q、输入参考代理和默认几何预算，接收原编号的矩形和七个允许输入。

内部对照对每题只运行一次 v020，直接给原始输出和第二阶段结果评分，隔离第一阶段求解波动。正式公开验收用统一入口，记录端到端时间。v020 已接近本地 R=1 下界，GroupFlow 训练时观察到的收益规模未在此起点验证，输入代理接受可带来逐题退化。本版用于测量冻结策略的迁移效果。

v020 权重来自 `origin/main` 的 [v020 Release](https://github.com/xzx157/floorset-project/releases/tag/v020-checkpoint)。安装前核对 219,389,084 字节及原 [MODEL.json](../v020_refined_reference/MODEL.json) 的 SHA-256。[v048 设计与来源](../../../../layout_refinement/experiments/versions/v048_operator_q/DESIGN.md)

# v044 按共同预算选择拓扑和几何工作

复用 v020 Transformer、合法化、固定形状 QP 和形状邻域。固定形状阶段保留 v020 的模型与质量约束，在每次建模、原生求解和接受前检查分配到的截止时间。形状阶段沿用 v020 邻域和估计参考尺度，按剩余时间调用。超时或合法性检查失败时保留先前验收的布局。

这一实现通过 v057 内部对照运行。每题调用一次合法化器，向拓扑和几何传入原编号合法矩形与同一组神经矩形。[预算与候选设计](../../../../layout_refinement/experiments/versions/v057_shared_geometry_budget/DESIGN.md) · [截止时间诊断](../../../../layout_refinement/experiments/versions/v057_shared_geometry_budget/RESULTS.md)

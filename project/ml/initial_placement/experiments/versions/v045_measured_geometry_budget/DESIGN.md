# v045 完整 A 与实耗匹配的几何分配入口

从同样的合法化布局执行 v020 位置和共享形状优化。使用完整 A 时沿用原 QP 与形状参数。给拓扑候选分配截止时间时，使用 v044 限时 QP，并按 v020 原有的形状邻域顺序在每轮及时验收后保留结果。后续轮次跨线时仍可返回先前已验收的布局。[预算设计](../../../../layout_refinement/experiments/versions/v058_measured_geometry_budget/DESIGN.md)

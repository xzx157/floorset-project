# v052 合法化后拓扑筛选与几何精修二选一

本实验把当前两阶段流程拆成三个可观测部分：

1. Transformer 输出只经过 `legalize`，不执行 v020 的 fixed-shape QP 和 shape/frame neighborhood。
2. 从该合法布局构造 ECBL，使用 `GuidedEnvironment` 的快速 raw 目标筛选拓扑。该阶段不做最终尺寸 LP，也不运行两套几何精修。
3. 从同一份拓扑布局分别执行：
   - A：v020 的 fixed-shape QP 与 shape/frame neighborhood；
   - B：v048 operator search 与 v050 residual contact repair。

两套精修使用相同 case、相同拓扑输入和相同 seed。结果同时报告官方本地 R=1 Cost、硬合法性、软违反和实际耗时。A/B 不得混合执行，也不根据公开验证集选择。

## 边界

- 拓扑筛选中的 `snapshot.cost` 仍是快速几何代理，不能称为完全没有几何信息；它只用于选择拓扑，不执行最终尺寸 LP。
- B 自身包含拓扑/顺序动作，因此“B 更好”不能全部归因于连续几何；诊断必须同时查看 operator 接受数与布局变化。
- A/B 默认预算沿用各自当前入口，时间不是完全相等。首次比较先回答现有实现中哪一套更强，再决定是否做等时预算复核。
- 公开验证集不能参与训练或选择。若内部对照差异不稳定，本实验不替换 v040 或 v020。

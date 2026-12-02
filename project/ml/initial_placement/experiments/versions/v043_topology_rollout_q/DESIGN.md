# v043 终局回报拓扑 Q

复用 v042 的 Transformer 合法化、ECBL 搜索、raw 入围排序和 v020 几何 A。在每次前沿展开前，v056 用两个父节点的差异和剩余预算预测浅层相对 raw 的终局收益。超过内部校准门槛才切换分支。每题计入同样的四次展开和最多四次 A。此入口用于冻结模型的完整流程验收。[训练与调度设计](../../../../layout_refinement/experiments/versions/v056_topology_rollout_q/DESIGN.md)

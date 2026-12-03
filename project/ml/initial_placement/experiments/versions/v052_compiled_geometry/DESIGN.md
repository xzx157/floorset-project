# v052 等价算子加速

以 v050 的权重、约束和搜索过程为基线。先在经过划分审计的内部验证集分析完整求解热点，优先编译 Python 图运算和减少重复数据转换。保持 FP32 神经网络与原几何数值精度，不通过缩减搜索预算换取速度。公开验证集仅在实现冻结后验收。

## 文件介绍

- `profile_internal.py` 在内部验证集运行完整求解，记录逐例耗时、官方 R=1 布局成本和函数热点。
- `CHECKPOINTS.json` 引用 v020 的冻结 Transformer 权重。
- `DESIGN.md` 记录实现、验证和局限。

- audit_internal.py：交替顺序的内部完整配对。
- audit_operators.py：图和边界容差的差分校验。
- kernels.py：编译图、连通和硬检查。
- runtime.py：原几何函数的私有依赖字典。
- my_optimizer.py：用于包内内部测试的全程编译原型。
- INTERNAL_EVIDENCE.json：内部摘要，不含原始布局。

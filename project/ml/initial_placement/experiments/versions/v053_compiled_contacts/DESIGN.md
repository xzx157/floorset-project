# v053 接触树与矩阵累加加速

继承 v052 的整数分离图约简、连通性和硬合法检查。批量计算接触距离，编译最小生成树、Prim 分组树和按原顺序的重复索引累加。保持原模型 FP32、几何 FP64、原约束与搜索上限。预热只读 ProblemInput 类型，避免第一次 solve 的额外即时编译。

## 文件介绍

- `kernels.py`：编译接触图、分组树及稀疏索引累加；初始化预热。
- `position.py`：v044 固定形状 QP 的独立副本，仅替换等价累加与图算子。
- `runtime.py`：为冻结的几何函数创建独立依赖，原模块全局变量不变。
- `my_optimizer.py`：官方 solve 入口，沿用 v050 全流程和原权重。
- `CHECKPOINTS.json`：声明共享冻结权重。
- `DESIGN.md`：实现及验证说明。

- audit_operators.py：600 组接触图、分组树与逐位累加校验。
- INTERNAL_EVIDENCE.json：内部配对和函数热点。

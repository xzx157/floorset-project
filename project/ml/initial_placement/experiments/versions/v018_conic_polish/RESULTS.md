# v018_conic_polish 实验结果

本版源码、校准与权重按MODEL.json指纹保存；原始内部结果及坐标留在课程服务器。公开参考估分不等同于组织方榜单。

## 内部证据

| 试验 | 范围 | 汇总 |
|---|---|---|
| v018-conic36 | Full paired solve; exceptions explicitly cost10; old wall-clock QP may vary | {"v008_guarded_polish":{"cases":36,"feasible":36,"weighted_cost":1.2786507101319953,"solve_seconds":20.94448732677847},"v018_conic_polish":{"cases":36,"feasible":0,"weighted_cost":10.0,"solve_seconds":20.236709624528885}} |

未进行公开验收。Clarabel返回Python列表，原型直接reshape导致接口异常，完整36例按失败成本10保留，没有过滤失败。修正版为v019，未覆盖本版源码。

## 文件介绍

- DESIGN.md：算法、预算、约束处理与局限。
- MODEL.json：源文件、权重、校准和冻结状态。
- INTERNAL_EVIDENCE.json：上述内部报告指纹与逐例比较。
- 本目录各Python文件：算法源码，具体职责见DESIGN.md和project/README.md文件树。
- PROXY_CALIBRATION.json：本版实际使用的训练校准。
- runs/：正式运行配置/摘要/诊断；无公开验收的原型不生成公开运行。

# v019_accurate_polish 实验结果

本版源码、校准与权重按MODEL.json指纹保存；原始内部结果及坐标留在课程服务器。公开参考估分不等同于组织方榜单。

## 内部证据

| 试验 | 范围 | 汇总 |
|---|---|---|
| v019-accurate36 | Full paired solve; exceptions explicitly cost10; old wall-clock QP may vary | {"v008_guarded_polish":{"cases":36,"feasible":36,"weighted_cost":1.2786401222843728,"solve_seconds":21.995177638716996},"v019_accurate_polish":{"cases":36,"feasible":36,"weighted_cost":1.2022883638084618,"solve_seconds":35.718990840017796}} |
| v020-combined36 | Full paired solve; exceptions explicitly cost10; old wall-clock QP may vary | {"v008_guarded_polish":{"cases":36,"feasible":36,"weighted_cost":1.266693506968117,"solve_seconds":23.44361099600792},"v019_accurate_polish":{"cases":36,"feasible":36,"weighted_cost":1.2135605655490436,"solve_seconds":37.22292517591268},"v020_refined_reference":{"cases":36,"feasible":36,"weighted_cost":1.2116721839102274,"solve_seconds":41.699716130271554}} |

仅内部研究，未作为当前推荐，也未进行本版公开验收。完整质量、成本、时间及失败记录见INTERNAL_EVIDENCE.json；不能给本版填官方公开分。

## 文件介绍

- DESIGN.md：算法、预算、约束处理与局限。
- MODEL.json：源文件、权重、校准和冻结状态。
- INTERNAL_EVIDENCE.json：上述内部报告指纹与逐例比较。
- 本目录各Python文件：算法源码，具体职责见DESIGN.md和project/README.md文件树。
- PROXY_CALIBRATION.json：本版实际使用的训练校准。
- runs/：正式运行配置/摘要/诊断；无公开验收的原型不生成公开运行。

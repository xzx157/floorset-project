# v010_shape_neighborhood 实验结果

本版源码、校准与权重按MODEL.json指纹保存；原始内部结果及坐标留在课程服务器。公开参考估分不等同于组织方榜单。

## 内部证据

| 试验 | 范围 | 汇总 |
|---|---|---|
| v010-shape-dev12 | Fixed saved internal layouts; additional postprocessing time only | {"cases":12,"feasible":12,"old":1.4942095087667757,"new":1.4437432724128652,"seconds":4.765161821618676,"improved":10,"regressed":0} |
| v010-shape-wide48 | Fixed saved internal layouts; additional postprocessing time only | {"cases":48,"feasible":48,"old":1.3221458425657535,"new":1.2635438814099302,"seconds":29.66153442952782,"improved":41,"regressed":0} |

仅内部研究，未作为当前推荐，也未进行本版公开验收。完整质量、成本、时间及失败记录见INTERNAL_EVIDENCE.json；不能给本版填官方公开分。

## 文件介绍

- DESIGN.md：算法、预算、约束处理与局限。
- MODEL.json：源文件、权重、校准和冻结状态。
- INTERNAL_EVIDENCE.json：上述内部报告指纹与逐例比较。
- 本目录各Python文件：算法源码，具体职责见DESIGN.md和project/README.md文件树。
- PROXY_CALIBRATION.json：本版实际使用的训练校准。
- runs/：正式运行配置/摘要/诊断；无公开验收的原型不生成公开运行。

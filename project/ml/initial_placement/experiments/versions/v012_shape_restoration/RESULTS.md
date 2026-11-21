# v012_shape_restoration 实验结果

本版源码、校准与权重按MODEL.json指纹保存；原始内部结果及坐标留在课程服务器。公开参考估分不等同于组织方榜单。

## 内部证据

| 试验 | 范围 | 汇总 |
|---|---|---|
| v012-restoration48 | Fixed saved internal layouts; additional postprocessing time only | {"cases":48,"feasible":48,"old":1.3221458425657535,"new":1.2504114265893331,"seconds":35.34142424818128,"improved":44,"regressed":0} |
| v012-medium48 | Fixed saved internal layouts; additional postprocessing time only | {"cases":48,"feasible":48,"old":1.3221458425657535,"new":1.2579439415461837,"seconds":15.61736753769219,"improved":43,"regressed":0} |
| v016-quality36 | Complete paired solve; original v008 prefix may differ because of wall-clock QP exits | {"v008_guarded_polish":{"cases":36,"feasible":36,"weighted_cost":1.1844278557476138,"solve_seconds":16.33172353450209},"v012_shape_restoration":{"cases":36,"feasible":36,"weighted_cost":1.1382681901063636,"solve_seconds":42.905976126901805},"v016_guarded_multistart":{"cases":36,"feasible":36,"weighted_cost":1.147644990788532,"solve_seconds":41.73119083046913}} |

公开100例：本地1.0708748483、Alpha历史时间参考0.7670433440，100例硬合法且非负，未采用。线长/面积改善，但高权重大例的旧限时QP初始结果变化及新增时间导致回退。QUALITY_AUDIT.json核对其本次精修100例均不高于自身初始结果；不能把此性质外推到独立运行的v008。

## 文件介绍

- DESIGN.md：算法、预算、约束处理与局限。
- MODEL.json：源文件、权重、校准和冻结状态。
- INTERNAL_EVIDENCE.json：上述内部报告指纹与逐例比较。
- 本目录各Python文件：算法源码，具体职责见DESIGN.md和project/README.md文件树。
- PROXY_CALIBRATION.json：本版实际使用的训练校准。
- runs/：正式运行配置/摘要/诊断；无公开验收的原型不生成公开运行。

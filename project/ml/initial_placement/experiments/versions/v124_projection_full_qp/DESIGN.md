# v124_projection_full_qp

Preserve the v118 tight1e-9 initial projection, full continuous iterations and original three-start recovery. Position-QP-focused budget variant {'qp_setup': 0.004, 'qp_per_block': 0.0005, 'shape_per_block': 0.0}. Developed after internal120 revealed QP-sensitive difficult cases; no public case was used. All final hard checks and original shared weights retained.

Files: my_optimizer.py uses private v100 runtime; CONFIG.json freezes budgets/backend, CHECKPOINTS.json shared weights, DESIGN.md method and limits; runs/ contains ignored raw records.

- INTERNAL_EVIDENCE.json：本候选全部内部比较摘要、原SHA及证据路径。

- PUBLIC_EVIDENCE.json：三轮完整公开验收、35秒/5%与采用状态。

## 正式结果

当前采用入口。三轮均值33.174990秒，范围32.993200–33.280063；R=1成本1.044921610，相对固定v57增加1.224%；主时间估分0.766941251。全部900次三方案求解硬合法且原坐标重评分一致。报告见project/model_test/target35/a100/target35_20261204_133323/RESULTS.md。


## 后续采用状态

本版保持原算法与历史35秒验收。当前部署已切换v156，三轮21.193秒，完整新对照见project/model_test/speed_floor/a100/speed_floor_20261204_165800/RESULTS.md。当前入口以第一阶段SELECTED.json为准。

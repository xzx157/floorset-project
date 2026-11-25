# 两阶段学习布局

第一阶段独立完成约束输入到合法矩形，当前保留v020。第二阶段由其负责人维护，未接入正式结果。设计、训练、约束和测评见[最终说明](../docs/FINAL_REPORT.md)。

## 文件介绍

| 文件 | 内容 |
|---|---|
| initial_placement/README.md | 第一阶段逐个源码和证据文件介绍 |
| initial_placement/fetch_transformer_data.py | 原始数据下载与哈希 |
| initial_placement/transformer_dataset.py | 数据隔离和允许几何 |
| initial_placement/train_transformer.py | 单GPU训练与恢复 |
| initial_placement/experiments/versions/v020_refined_reference/my_optimizer.py | 第一阶段正式入口 |
| layout_refinement/README.md | 第二阶段接口及文件说明 |
| layout_refinement/model.py | 第二阶段候选收益网络，保持原样 |
| layout_refinement/train.py | 第二阶段独立训练入口，保持原样 |

完整逐文件树见[项目README](../README.md)。

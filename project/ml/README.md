# 两阶段学习求解器

第一阶段独立完成官方约束到合法布局，当前推荐 **v020_refined_reference**；第二阶段由其负责人维护，当前未接入正式求解。

两人协作以[交接协议 v2](../docs/RL_HANDOFF_V2.md)为准，第一阶段交付合法矩形，RL 上游解码确定 rooms 和模块尺寸，再用位置 LP 优化 room 内偏移并计算奖励。

单A100公开100例全部硬合法、非负且重评分一致。**Alpha官方历史逐例时间参考0.739267，本地R=1分1.042542，完整solve95.56秒**；参考分不是榜单，0.7尚未达到。[完整结果](initial_placement/experiments/versions/v020_refined_reference/RESULTS.md)

原Transformer第10轮权重不变。高精度QP、共享形状搜索和仅训练集拟合的参考代理改善质量，代理取舍存在估计风险。公开长期选择偏差保留。第二阶段提供独立的[固定 room 位置 LP](layout_refinement/README.md#几何优化调用)，尚未接入这些正式结果。

## 文件介绍

| 文件 | 内容 |
|---|---|
| [README.md](README.md) | 两阶段职责与当前指标 |
| [RL_HANDOFF_V2.md](../docs/RL_HANDOFF_V2.md) | 第一阶段与 RL 搜索的固定 room 接口及验收要求 |
| [initial_placement/README.md](initial_placement/README.md) | 第一阶段每个源码、报告与服务器文件 |
| [fetch_transformer_data.py](initial_placement/fetch_transformer_data.py) | 原始数据来源和下载哈希 |
| [transformer_dataset.py](initial_placement/transformer_dataset.py) | 审计绑定和干净划分 |
| [train_transformer.py](initial_placement/train_transformer.py) | 单GPU训练与恢复 |
| [input.py](initial_placement/experiments/versions/v020_refined_reference/input.py) | 输入模块、引脚、约束组token及成对关系 |
| [model.py](initial_placement/experiments/versions/v020_refined_reference/model.py) | 512维/8头/12编码层/4解码层的关系Transformer |
| [output.py](initial_placement/experiments/versions/v020_refined_reference/output.py) | 中心和共享形状解码，恢复固定/预放置 |
| [loss.py](initial_placement/experiments/versions/v020_refined_reference/loss.py) | 原训练监督、几何课程和可微松弛目标 |
| [my_optimizer.py](initial_placement/experiments/versions/v020_refined_reference/my_optimizer.py) | 原权重加载、官方solve与第一阶段完整调度 |
| [continuous.py](initial_placement/experiments/versions/v020_refined_reference/continuous.py) | 原L-BFGS-B中心/共享形状候选 |
| [geometry.py](initial_placement/experiments/versions/v020_refined_reference/geometry.py) | 相容MIB形状、量化与实际硬检查 |
| [conic.py](initial_placement/experiments/versions/v020_refined_reference/conic.py) | 原候选位置/尺寸联合面积锥合法化 |
| [topology.py](initial_placement/experiments/versions/v020_refined_reference/topology.py) | 分离DAG的传递边约简 |
| [kernels.py](initial_placement/experiments/versions/v020_refined_reference/kernels.py) | 缓存线长、外框、软违反与关系选择 |
| [scanline.py](initial_placement/experiments/versions/v020_refined_reference/scanline.py) | 复用v008逐位等价的编译扫描线 |
| [legalize.py](initial_placement/experiments/versions/v020_refined_reference/legalize.py) | 原候选生成、最多两路并行搜索及检查 |
| [contact_repair.py](initial_placement/experiments/versions/v020_refined_reference/contact_repair.py) | 短程分组接触平移修复 |
| [polish.py](initial_placement/experiments/versions/v020_refined_reference/polish.py) | 高精度Clarabel固定尺寸QP与保护接收 |
| [neighborhood.py](initial_placement/experiments/versions/v020_refined_reference/neighborhood.py) | 可移动外框、共享形状、线长支撑平面及代理取舍 |
| [proxy.py](initial_placement/experiments/versions/v020_refined_reference/proxy.py) | 16维输入/原神经输出特征与双参考代理预测 |
| [MODEL.json](initial_placement/experiments/versions/v020_refined_reference/MODEL.json) | 冻结来源与指纹 |
| [PROXY_CALIBRATION.json](initial_placement/experiments/versions/v020_refined_reference/PROXY_CALIBRATION.json) | 原校准与双代理拟合参数 |
| [INTERNAL_EVIDENCE.json](initial_placement/experiments/versions/v020_refined_reference/INTERNAL_EVIDENCE.json) | 内部选型及训练隔离 |
| [RESULTS.md](initial_placement/experiments/versions/v020_refined_reference/RESULTS.md) | 正式公式各项和所有局限 |
| [experiments/INDEX.md](initial_placement/experiments/INDEX.md) | 所有正式运行 |
| [layout_refinement/README.md](layout_refinement/README.md) | 第二阶段接口与每文件职责 |
| [layout_refinement/geometry.py](layout_refinement/geometry.py) | 给定 room/尺寸后的 block 偏移 LP 与硬软检查 |
| [layout_refinement/model.py](layout_refinement/model.py) | 第二阶段候选收益网络，保持原样 |
| [layout_refinement/train.py](layout_refinement/train.py) | 第二阶段独立训练入口，保持原样 |

权重checkpoints/model.pt及完整solutions.json/result.json/rescore.json/run.log仅服务器保存。所有历史具体文件见[project文件树](../README.md)，全部实验选择见[质量研究](../docs/QUALITY_RESEARCH.md)。

# 两阶段学习求解器

第一阶段从官方约束生成合法初始布局，当前为 `v004_compact`。第二阶段从初始布局出发改进结果，其网络和合法性处理由第二阶段负责人维护；当前正式验证仅运行第一阶段。

第一阶段有 54,829,419 个参数，在单张 A100 80GB 上用 56,000 个原始布局训练。完整 100 例官方本地验证加权成本（R=1） **1.669295**，100/100 可行，保存坐标后重评分一致。[第一阶段设计与结果](initial_placement/README.md)

`MyOptimizer.solve(...)` 返回原模块顺序的 `list[tuple[float,float,float,float]]`，每项为 `(x,y,w,h)`。第二阶段可以接收原约束及这份矩形列表。

## 文件介绍

| 文件 | 用途 |
|---|---|
| [README.md](README.md) | 两阶段职责和入口 |
| [initial_placement/README.md](initial_placement/README.md) | 第一阶段具体文件、产物与修改位置 |
| [fetch_transformer_data.py](initial_placement/fetch_transformer_data.py) | 获取原始数据及哈希 |
| [transformer_dataset.py](initial_placement/transformer_dataset.py) | 数据划分和监督目标 |
| [train_transformer.py](initial_placement/train_transformer.py) | 单 GPU 训练与恢复 |
| [experiments/INDEX.md](initial_placement/experiments/INDEX.md) | 第一阶段正式验证记录 |
| [v004_compact/DESIGN.md](initial_placement/experiments/versions/v004_compact/DESIGN.md) | 模型和合法化设计 |
| [v004_compact/MODEL.json](initial_placement/experiments/versions/v004_compact/MODEL.json) | 训练来源、权重指纹和验收结果 |
| [DATA_AUDIT.json](initial_placement/experiments/versions/v004_compact/DATA_AUDIT.json) | 样本级审计及共享几何排除 |
| [CLEAN_SELECTION.json](initial_placement/experiments/versions/v004_compact/CLEAN_SELECTION.json) | 10,752 例干净内部集的第 9、10 轮复核 |
| [v004_compact/input.py](initial_placement/experiments/versions/v004_compact/input.py) | Token 和约束关系 |
| [v004_compact/model.py](initial_placement/experiments/versions/v004_compact/model.py) | Transformer 与预测头 |
| [v004_compact/output.py](initial_placement/experiments/versions/v004_compact/output.py) | 面积与共享形状解码 |
| [v004_compact/loss.py](initial_placement/experiments/versions/v004_compact/loss.py) | 监督、几何和位移损失 |
| [v004_compact/flexible.py](initial_placement/experiments/versions/v004_compact/flexible.py) | 可变形约束投影 |
| [v004_compact/legalize.py](initial_placement/experiments/versions/v004_compact/legalize.py) | 合法化与最终检查 |
| [v004_compact/contact_repair.py](initial_placement/experiments/versions/v004_compact/contact_repair.py) | 分组接触修复 |
| [kernels.py](initial_placement/experiments/versions/v004_compact/kernels.py) | 批量扫描线、方向选择和缓存的质量统计 |
| [compact.py](initial_placement/experiments/versions/v004_compact/compact.py) | 活跃集 IRLS-QP 线长及面积紧凑化 |
| [v004_compact/my_optimizer.py](initial_placement/experiments/versions/v004_compact/my_optimizer.py) | 官方求解入口 |
| [layout_refinement/README.md](layout_refinement/README.md) | 第二阶段数据契约与接口 |
| [layout_refinement/model.py](layout_refinement/model.py) | 候选收益预测模型 |
| [layout_refinement/train.py](layout_refinement/train.py) | 第二阶段独立训练入口 |

正式运行的 `config.json`、`summary.json`、`diagnostics.json` 由[实验索引](initial_placement/experiments/INDEX.md)进入，分别记录指纹、得分和约束诊断。服务器上的 `model.pt`、`model.training.json` 保存权重及完整训练记录；`solutions.json`、`result.json`、`rescore.json`、`run.log` 保存坐标与验证产物。具体路径见第一阶段 README。

数据、环境和复现见 [Transformer 训练与验证](../docs/TRANSFORMER_TRAINING.md)。本轮不新增梯度训练，开发使用内部分片，公开验证只作最终验收；旧 v003 的公开验证调参历史保留说明。

与 v003 相比，本轮官方本地成本由 1.853016 降至 1.669295，100 例 solve 合计由 302.28 秒缩短至 221.56 秒；两版均 100/100 可行。初始化单列，正式比赛时间中位数仍未知。[评分与计时口径](../docs/TIMING_AND_SCORING.md)。

内部原留出 11,200 例发现 448 个共享参考布局，现已从验证索引中排除，干净内部集为 10,752 例。第 10 轮经完整干净集复核仍胜于第 9 轮；生产权重和公开验收输出未变。原训练指标与旧内部 24 例的独立性限制见[数据协议](../docs/DATA_PROTOCOL.md)。

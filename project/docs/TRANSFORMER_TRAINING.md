# v160 的训练与权重来源

v160 有两个学习任务。关系 Transformer 从给定约束预测全局布局。有限步数的 Q 函数从实际执行过的候选动作中学习尝试顺序。二者分别训练，推理时由几何检查连接。公开验证数据不参与梯度更新、回归拟合或动作价值拟合。

## 初始布局网络

| 项目 | 配置 |
|---|---|
| 参数量 | 54,829,419 |
| 架构 | 512 维、8 个注意力头、12 层关系编码器、4 层模块解码器、前馈层宽度 2,048 |
| 训练规模 | 56,000 个原始布局，批大小 128，单张 A100 80GB |
| 优化 | AdamW，最大学习率 0.0002，权重衰减 0.01，梯度范数上限 1 |
| 精度 | 训练前向使用 BF16 混合精度，几何损失与发布推理使用 FP32 |
| 发布权重 | 第 10 轮，10,752 个去重内部验证样本上的固定目标损失为 0.0711204741 |

[损失函数](../ml/initial_placement/experiments/versions/v020_refined_reference/loss.py) 将任务分成两个部分。第一部分比较预测和目标的中心、对数宽高比、相对方向和组内接触。第二部分直接约束布局几何。下式的每一项均代表实现中对应的损失值。

```text
监督损失 = 中心 + 0.1 × 形状 + 0.05 × 方向 + 0.02 × 接触分类
几何损失 = 0.15 × 线长 + 0.1 × 外框 + 3 × 重叠 + 贴边
         + 0.5 × 组内接触间距 + 2 × 位移
总损失   = 监督损失 + λ × 几何损失
```

前三轮 λ 为 0，第 4 至 8 轮每轮增加 0.2，随后保持 1。四步松弛计算提供位移目标。损失计算对该目标停止梯度，预测坐标仍接收梯度。正式推理使用的锥规划和房间搜索不参与反向传播。

[尺度校准](../ml/initial_placement/experiments/versions/v020_refined_reference/PROXY_CALIBRATION.json) 中的初始线长与填充率统计来自 200 个训练布局。另两个岭回归模型分别预测参考线长和包围盒面积，使用网络初值与输入派生的 16 个特征，在 3,000 个训练布局上拟合。1,024 个去重内部验证样本只用于估计误差。预测值供几何精修筛选候选，不作为真实评分参考。

## 动作价值拟合

[训练程序](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/train.py) 固定第一阶段权重与求解配置，从内部训练分片收集 432 个初始布局，执行局部动作并记录几何验收结果。成功动作按质量上界的改善量获得奖励，失败动作扣除尝试代价。拟合按剩余 1 到 12 次尝试依次进行。每一步使用可选集合中其余动作的统计量，因此删除失败动作后会重新排序。

策略的输入维度、回报与停止规则见[动作设计](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/DESIGN.md)。训练规模和内部复核见 [TRAINING.json](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/TRAINING.json)。推理直接使用发布的 `larger12.npz`。

## 文件介绍

| 文件 | 用途 |
|---|---|
| [fetch_transformer_data.py](../ml/initial_placement/fetch_transformer_data.py) | 获取原始训练分片与清单 |
| [audit_data_split.py](../scripts/audit_data_split.py) | 识别数据交集和重复参考几何 |
| [transformer_dataset.py](../ml/initial_placement/transformer_dataset.py) | 按审计清单读取有效样本 |
| [train_transformer.py](../ml/initial_placement/train_transformer.py) | 优化器、学习率、训练循环与检查点 |
| [fit_quality_proxies.py](../scripts/fit_quality_proxies.py) | 固定 Transformer 拟合两项参考值 |
| [collect.py](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/collect.py) | 生成动作价值训练的合法初值 |
| [policy.py](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/policy.py) | 状态特征、有限步数拟合及推理 |
| [CHECKPOINT.md](../ml/initial_placement/experiments/versions/v020_refined_reference/CHECKPOINT.md) | 发布权重的获取与校验 |

训练数据的使用范围和复核限制见[数据协议](DATA_PROTOCOL.md)。复现公开验证结果只需按[运行指南](../GUIDE.md)加载发布权重。

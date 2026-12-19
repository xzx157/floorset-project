# v160 的两份权重

[发布清单](../../../SELECTED.json) 记录文件路径与 SHA-256。[运行指南](../../../../../GUIDE.md) 包含下载和自动校验命令。以下路径以仓库根目录为起点。

## 关系 Transformer

从 [GitHub Release](https://github.com/xzx157/floorset-project/releases/tag/v020-checkpoint) 下载 `model.pt`。该文件为 219,389,084 字节，包含网络配置与第 10 轮的 54,829,419 个参数。它单独分发，克隆代码后需另行下载。

```text
project/ml/initial_placement/experiments/versions/v020_refined_reference/checkpoints/model.pt
SHA-256  eace4c2dc2c0c8a4d35ee963f998f023dd473324d460ed7d78315d9243af4b27
```

## ECBL 动作价值函数

[larger12.npz](../../../../layout_refinement/experiments/versions/v067_ecbl_room_q/checkpoints/larger12.npz) 为 10,422 字节，随仓库提供。文件保存标准化统计量和 12 组有限步数线性系数。

```text
project/ml/layout_refinement/experiments/versions/v067_ecbl_room_q/checkpoints/larger12.npz
SHA-256  858ae2c499695df8461538f6cfd070e5658baa077c8a4035ac55f8360b480060
```

## 文件介绍

| 文件 | 用途 |
|---|---|
| [CHECKPOINT.json](CHECKPOINT.json) | Transformer 的发布地址、架构与文件指纹 |
| [PROXY_CALIBRATION.json](PROXY_CALIBRATION.json) | 推理使用的尺度和参考值回归系数，随源码提供 |
| [CHECKPOINTS.json](../v160_ecbl_room_q/CHECKPOINTS.json) | v160 加载两份权重时使用的相对路径 |
| [my_optimizer.py](../v160_ecbl_room_q/my_optimizer.py) | 同时加载两个阶段的完整求解入口 |
| [v160.json](../../../../../model_test/v160.json) | 使用这两份权重得到的完整公开验证结果 |

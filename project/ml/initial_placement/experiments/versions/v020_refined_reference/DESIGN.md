# v160 的关系 Transformer

模块、外部引脚和约束组通过 [input.py](input.py) 编码。[model.py](model.py) 预测中心、对数宽高比、相对方向和接触倾向。[output.py](output.py) 将面积和形状还原为几何，锁定固定尺寸与预放置矩形。该组件随完整求解器加载。

[约束和特征](../../../README.md) · [训练方法](../../../../../docs/TRANSFORMER_TRAINING.md) · [权重校验](CHECKPOINT.md) · [v160 求解入口](../v160_ecbl_room_q/my_optimizer.py)

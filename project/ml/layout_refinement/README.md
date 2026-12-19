# v160 局部布局改进

第二阶段接收合法布局，尝试减少贴边和分组违反。它先把平面分解为有模块占用的矩形区域与空白区域，以下统称为房间。扩展角块列表（ECBL）与墙图记录房间之间的相邻关系和分隔墙。这一表示参考 Dong 等人的 *An Optimum Placement Search Algorithm Based on Extended Corner Block List*。房间能容纳模块的范围与模块实际占用的范围可以不同。

## 搜索如何执行

1. **定位未满足的约束。** 基础交换搜索检查边界、连通分量和相邻空白。只有返回的统计仍含贴边或分组违反，才启动学习策略。
2. **生成动作。** 选取最多 10 个目标模块，寻找指定外边界或其他分量附近的房间。按距离、尺寸相容性和破坏现有接触的风险保留最多 96 个候选。可插入空房、交换占用者或重新划分局部房间。
3. **按价值选动作。** CPU 上的线性 Q 函数以 24 维动作特征、其余候选的统计量及剩余次数预测价值。选中动作后将它从集合删除。每个动作独立作用于同一个合法布局。
4. **重新放置并验收。** 固定房间与尺寸后，在允许区间内调整局部偏移。候选必须硬合法、坐标非负，三类软违反各自不增加且合计严格减少，质量上界须小于 1。第一次通过即返回。最多试探 12 次，耗尽候选或预算后返回原布局。

例如，目标模块需贴左边，左侧空房宽度足够。策略可以优先试探插入动作。如果移走它会断开原接触组，使分组违反增加，这个动作就被拒绝，即使贴边成功也不会提交。

## 文件介绍

| 文件 | 用途 |
|---|---|
| [geometry.py](geometry.py) | 从官方参数构造问题、检查硬合法性并统计三类软违反 |
| [ecbl.py](experiments/versions/v003_topology_ppo/ecbl.py) | ECBL 编解码和墙图 |
| [slots.py](../initial_placement/experiments/versions/v050_ecbl_slot_search/slots.py) | 将墙图映射到当前矩形坐标 |
| [基础 search.py](../initial_placement/experiments/versions/v050_ecbl_slot_search/search.py) | 基础交换、重划和含时间的候选保护 |
| [rooms.py](experiments/versions/v067_ecbl_room_q/rooms.py) | 候选生成、特征提取、尺寸和偏移求解 |
| [policy.py](experiments/versions/v067_ecbl_room_q/policy.py) | 有限步数的线性 Q 函数、拟合与加载 |
| [search.py](experiments/versions/v067_ecbl_room_q/search.py) | 独立动作试探、硬检查和回退 |
| [larger12.npz](experiments/versions/v067_ecbl_room_q/checkpoints/larger12.npz) | 随仓库发布的 12 步动作价值权重 |
| [collect.py](experiments/versions/v067_ecbl_room_q/collect.py) | 从内部分片产生初始布局 |
| [data.py](experiments/versions/v067_ecbl_room_q/data.py) | 样本身份、来源和几何校验 |
| [train.py](experiments/versions/v067_ecbl_room_q/train.py) | 执行动作、构造回报并拟合策略 |
| [evaluate.py](experiments/versions/v067_ecbl_room_q/evaluate.py) | 固定初值下的内部验证 |
| [TRAINING.json](experiments/versions/v067_ecbl_room_q/TRAINING.json) | 训练规模、数据划分与权重指纹 |
| [DESIGN.md](experiments/versions/v067_ecbl_room_q/DESIGN.md) | 特征、训练目标与验收公式 |
| [test_ecbl_room_q.py](../../tests/test_ecbl_room_q.py) | 动作、权重格式和验收逻辑的合成测试 |

完整入口和第一阶段见[两阶段流程](../README.md)。公开成绩按整个求解过程统计，无法由总分单独推断动作排序的贡献。

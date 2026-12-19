# v160 的房间表示与基础交换

房间和空白块的表示参考 Dong 等人的 *An Optimum Placement Search Algorithm Based on Extended Corner Block List*。[slots.py](slots.py) 在实际坐标中恢复 ECBL 墙图。编码使用几何副本处理浮点容差，实际尺寸、预放置坐标和返回值仍以原始矩形为准。

[search.py](search.py) 在剩余边界和分组违反附近搜索房间交换或局部重划。通过软违反与硬约束检查的候选还需满足包含本次额外耗时的倍率上界。返回的布局和软违反统计供 [v160 调度器](../v160_ecbl_room_q/my_optimizer.py) 决定是否继续搜索。详见[局部动作说明](../../../../layout_refinement/README.md)。

# v160 的几何交接

第一阶段交付按输入编号排列的合法矩形。第二阶段接收同一组 `solve` 参数与 N 行 `(x, y, w, h)`。预放置块保留位置和尺寸，固定形状块保留宽高，外部引脚保持原坐标。两个阶段均以真实几何检查结果为准。

[房间映射](../ml/initial_placement/experiments/versions/v050_ecbl_slot_search/slots.py) 记录矩形分区、模块编号与墙坐标。ECBL 中的空白区域是可用房间，输出时不增加模块。只有在矩形布局没有改变时才能复用房间映射。改变拓扑后先解码新的房间、模块归属和尺寸，再在允许区间内求解局部偏移。

[几何检查](../ml/layout_refinement/geometry.py) 对实际矩形检验硬约束并计算贴边、分组和同形违反。无法构造房间、解码失败或验收未通过时，保留当前合法矩形。动作状态与停止条件见[搜索接口](RL_SEARCH_V3.md)。

[固定房间几何接口的原始字段定义](https://github.com/xzx157/floorset-project/blob/d4fcecc5ff33711df42bc1e0a83284c7e2c81641/project/docs/RL_HANDOFF_V2.md)保留在对应的源码快照中。

# v160 的房间搜索接口

[完整求解器](../ml/initial_placement/experiments/versions/v160_ecbl_room_q/my_optimizer.py) 持有本题的合法布局与基础搜索统计。只有基础交换报告的 `soft_after` 中贴边或分组计数非零时，才构造学习搜索的动作集合。

[动作搜索](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/search.py) 以当前合法布局为根，使用固定的房间映射、未尝试动作掩码和剩余次数。每个子节点只对应一次拓扑动作。失败会删去该动作并减少预算，根布局不变。成功返回通过真实几何验收的矩形。进入下一题前清空上一题的墙图。

| 字段 | 含义 |
|---|---|
| `actions` | 生成的候选动作数 |
| `trials` | 实际检查的动作数，最多 12 |
| `accepted` | 是否找到合格动作 |
| `bound` | 已接受动作的质量倍率上界，未接受时为 1 |
| `index`、`kind` | 成功时记录的动作编号与类别 |
| `seconds` | 当前学习搜索耗时，计入完整求解时间 |

这些字段位于 `last_diagnostics["ecbl"]["room_q"]`。未触发学习搜索时不存在该字段。正式评分由返回矩形重新计算。详见[几何交接](RL_HANDOFF_V2.md)与[动作价值函数](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/DESIGN.md)。

[通用搜索接口的原始字段定义](https://github.com/xzx157/floorset-project/blob/d4fcecc5ff33711df42bc1e0a83284c7e2c81641/project/docs/RL_SEARCH_V3.md)保留在对应的源码快照中。v160 的独立动作探测使用上述局部接口。

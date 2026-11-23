# v020 reference-only graph PPO

本版验证“完全不用 GroupFlow”的图 PPO 预训练链路，并执行预训练后的 P0A/P0B。它不改写 v018/v019 的归档训练结果，也不使用 GroupFlow 生成初值、候选缓存或后置质量模型。

## 训练来源

原始 FloorSet-Lite 分片只包含输入、目标参考布局、B*-tree 和参考指标，没有同实例的较差初值或搜索轨迹。本版从训练划分的目标参考布局出发，通过合法 ECBL 编辑生成 1/2/4/8 步扰动初值。每次扰动均重新解码并检查硬合法，未通过检查的题按原因拒绝。

Actor 从 `v004_reference.npz` 初始化。该检查点是参考布局扰动训练得到的 `ecbl_ppo/v1` 权重；加载时通过显式零扩展迁移到 13/36 维 `ecbl_ppo/v2`。不使用 v010/v019 的 GroupFlow 微调谱系。

参考尺度模型只使用训练布局参考指标拟合。v014 后置质量树含 GroupFlow 候选监督，本版不加载；图搜索和入围直接使用校准原始分，Actor 保留一个入围位置。

## 图 PPO 训练

本版复用 v018 的 Plackett-Luce 全菜单排序和图搜索职责：

1. 从参考扰动初值完成一次尺寸/位置精评，形成保底。
2. 每轮按原 v032 规则扩展 frontier，Actor 对完整候选菜单排序，影响孩子保留、父节点选择、frontier 裁剪和入围。
3. 图结束后对最多六个拓扑做尺寸退火和固定 room 位置 LP。
4. 奖励为 `100 * log(initial_sized_cost / final_best_cost)`，最终成本来自实际硬合法布局。

与 v018 不同，尺寸评价种子由拓扑内容确定，不随入围顺序改变；同一拓扑在不同排序下使用同一评价种子。所有比较分别记录实际新增 LP 和尺寸试探数。

## P0A

P0A 不需要 Actor，只检查候选空间和动作收益：

- 从无 Actor 图缓存中取原始分靠前和随机补充的候选；
- 对候选执行实际尺寸/位置评价；
- 比较 raw top-k、random top-k 和实际 oracle top-k；
- 按动作来源统计相对初值的官方 R=1 成本改善。

P0A 的 oracle 只表示已评价候选池内最优，不是全局最优。

## P0B

P0B 使用预训练检查点，固定初值、快评分上限、拓扑生成规则、候选精评预算和候选评价配置，在同一批内部验证题上比较：

- initial-only；
- raw calibrated graph，无 Actor；
- reference-only graph Actor；
- random shortlist；
- 已评价候选 oracle。

每组均使用官方本地 RuntimeFactor=1 成本做外部审计。P0B 还记录搜索图指纹是否变化以及最终成本是否变化。

## 边界

- 当前 P0B 是开发用的小规模预训练，不是完整训练收敛结论。
- 参考扰动初值不是 v020 分布；v020 权重到位后必须重做后训练和 P0B。
- 当前没有使用 GroupFlow，也没有使用由 GroupFlow 监督得到的后置质量树。
- 本版结果只能支持“当前 reference-only checkpoint 是否应继续扩训”，不能替代公开集或最终比赛验收。

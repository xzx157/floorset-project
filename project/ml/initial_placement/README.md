# v160 初始布局与合法化

[求解入口](experiments/versions/v160_ecbl_room_q/my_optimizer.py) 实现官方 `MyOptimizer.solve` 接口。第一阶段负责从原始约束生成合法矩形，随后将矩形交给[局部搜索](../layout_refinement/README.md)。完整配置见 [SELECTED.json](SELECTED.json)。

## 七项输入与返回值

| 参数 | 含义与使用方式 |
|---|---|
| `block_count` | 有效模块数 N，决定输出长度 |
| `area_targets` | 每个模块的目标面积，用于尺度归一化与尺寸还原 |
| `b2b_connectivity` | 模块间加权连线，进入注意力偏置和线长目标 |
| `p2b_connectivity` | 引脚与模块的加权连线 |
| `pins_pos` | 外部引脚的二维坐标，提供固定的空间参照 |
| `constraints` | 五列依次表示固定尺寸、预放置、MIB 同形组、Grouping 接触组、Boundary 贴边位掩码 |
| `target_positions` | 仅使用固定尺寸块的宽高和预放置块的完整矩形，自由块的参考坐标不可用 |

返回长度为 N 的列表，第 i 项 `(x, y, w, h)` 是原编号 i 的左下角、宽、高。坐标非负，宽高为正。预放置矩形保持不变，自由矩形的面积相对误差不超过 1%。

## 约束如何参与预测

每个模块、引脚和约束组对应一个 24 维特征向量，另加一个全局向量。五类成对关系分别描述连接强度、同形、同组、组成员和全局关系。编码器把这些关系投影到 8 个注意力头，在计算模块间注意力时直接使用。解码器只为模块发出位置查询。

| 约束 | 网络和解码 | 几何处理 |
|---|---|---|
| 固定尺寸、预放置 | 编码允许的几何并在解码时直接写回 | 锁定对应自由度，输出前再次核对 |
| 面积、同形 | 兼容的自由同形组共享面积和宽高比，兼容的固定成员提供规定宽高 | 共享尺寸变量，面积冲突时优先保证硬约束 |
| 分组接触 | 编码组成员，预测组内接触倾向 | 构造接触树，修复未连接的分量 |
| 贴边 | 按左、右、上、下拆分位掩码 | 先尝试严格贴边，再对未满足方向惩罚边距 |
| 不重叠 | 监督相对方向并对重叠区域计损失 | 建立分离不等式，直接检查最终矩形 |

网络输出的对数宽高比为 r，选定面积为 A。解码使用 `w = √A × exp(r/2)`、`h = √A × exp(−r/2)`，再从中心坐标减去半宽、半高得到左下角。固定形状和预放置优先于预测。连续优化和稀疏锥规划负责把可能重叠的预测修正为可行解。

## 文件介绍

以下路径按调用职责列出。入口加载共享组件，评测时保留整个仓库的相对目录结构。

| 文件 | 用途 |
|---|---|
| [SELECTED.json](SELECTED.json) | v160 发布清单 |
| [my_optimizer.py](experiments/versions/v160_ecbl_room_q/my_optimizer.py) | 官方入口和后续房间搜索调度 |
| [DESIGN.md](experiments/versions/v160_ecbl_room_q/DESIGN.md) | 具体预算、质量条件和失败处理 |
| [CHECKPOINTS.json](experiments/versions/v160_ecbl_room_q/CHECKPOINTS.json) | 两份权重文件的相对位置 |
| [CHECKPOINT.md](experiments/versions/v020_refined_reference/CHECKPOINT.md) | 下载与校验说明 |
| [input.py](experiments/versions/v020_refined_reference/input.py) | 特征、关系、已知几何掩码和组内共享 |
| [model.py](experiments/versions/v020_refined_reference/model.py) | 关系编码器、模块解码器及预测头 |
| [output.py](experiments/versions/v020_refined_reference/output.py) | 宽高、位置与固定几何解码 |
| [loss.py](experiments/versions/v020_refined_reference/loss.py) | 监督与几何训练损失 |
| [PROXY_CALIBRATION.json](experiments/versions/v020_refined_reference/PROXY_CALIBRATION.json) | 由训练数据拟合的尺度和双参考回归参数 |
| [proxy.py](experiments/versions/v020_refined_reference/proxy.py) | 从输入和网络初值预测线长与面积参考 |
| [legalize.py](experiments/versions/v142_single_quality17/legalize.py) | 多起点选择、软条件放松和合法回退 |
| [energy.py](experiments/versions/v157_lean_legalization/energy.py) | 连续目标和解析梯度 |
| [driver.py](experiments/versions/v126_direct_lbfgsb/driver.py) | SciPy L-BFGS-B 迭代与兼容性检查 |
| [my_optimizer.py 中的 needs_position](experiments/versions/v158_sparse_projection/my_optimizer.py) | 判定是否需要固定尺寸的位置优化 |
| [稀疏投影设计](experiments/versions/v158_sparse_projection/DESIGN.md) | 面积上下界、分离约束与接触判断 |
| [projection.py](experiments/versions/v158_sparse_projection/projection.py) | 稀疏约束、位置与尺寸联合投影 |
| [my_optimizer.py 中的 wall_cost](experiments/versions/v159_boundary_slack/my_optimizer.py) | 贴边松弛后的线性边距罚项 |
| [CONFIG.json](experiments/versions/v159_boundary_slack/CONFIG.json) | 实际使用的起点、迭代次数、时间预算与求解精度 |
| [backend.py](experiments/versions/v097_clarabel011_qdldl/backend.py) | 独立加载 Clarabel 0.11.1 |
| [polish.py](experiments/versions/v044_shared_geometry_budget/polish.py) | 固定尺寸的位置二次规划 |
| [geometry.py](experiments/versions/v125_skip_zero_work/geometry.py) | 调度位置和形状精修、扫描与接触修复 |
| [geometry.py 中的 refine_exact](experiments/versions/v048_exact_geometry/geometry.py) | 联合形状优化和候选筛选 |
| [sweep.py](experiments/versions/v048_exact_geometry/sweep.py) | 扫描可用的几何移动 |
| [repair.py](experiments/versions/v049_timed_contact_repair/repair.py) | 贴边和分组接触的局部修复 |
| [cache.py](experiments/versions/v154_cached_kernels/cache.py) | 缓存编译后的几何核 |
| [transformer_dataset.py](transformer_dataset.py) | 绑定分片与排除清单 |
| [train_transformer.py](train_transformer.py) | 训练和恢复逻辑，推理时无需调用 |

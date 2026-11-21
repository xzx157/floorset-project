# 两阶段学习求解器

第一阶段独立完成官方约束到合法布局，当前为 **v005_neural_physics**。第二阶段由其负责人维护，当前正式求解未接入第二阶段。

单张 A100 上，公开 100 例全部硬合法且非负，保存坐标后重评分一致。Alpha 官方历史时间参考估分 **0.779486**；官方本地 R=1 分 **1.099050**；solve 总计 **58.22 秒**。参考估分不是组织方榜单成绩。[各项指标与贡献](initial_placement/experiments/versions/v005_neural_physics/RESULTS.md)

网络有 54,829,419 参数，原训练 56,000 例，沿用原第 10 轮。内部验证审计后为 10,752 例，本版没有新增梯度训练。旧公开调参及 v004 负坐标限制见[第一阶段说明](initial_placement/README.md)。输出为原模块顺序的 `list[(x,y,w,h)]`。

## 文件介绍

| 文件 | 内容 |
|---|---|
| [README.md](README.md) | 两阶段职责与导航 |
| [initial_placement/README.md](initial_placement/README.md) | 第一阶段文件、服务器产物和修改方向 |
| [fetch_transformer_data.py](initial_placement/fetch_transformer_data.py) | 原始分片下载与哈希 |
| [transformer_dataset.py](initial_placement/transformer_dataset.py) | 审计绑定与监督数据 |
| [train_transformer.py](initial_placement/train_transformer.py) | 单 GPU 训练与恢复 |
| [experiments/INDEX.md](initial_placement/experiments/INDEX.md) | 正式验证索引 |
| [input.py](initial_placement/experiments/versions/v005_neural_physics/input.py) | 官方条件、token 与连线/约束关系编码 |
| [model.py](initial_placement/experiments/versions/v005_neural_physics/model.py) | 12 层关系编码器、4 层查询解码器和预测头 |
| [output.py](initial_placement/experiments/versions/v005_neural_physics/output.py) | 面积/宽高比解码、共享同形尺寸、固定几何恢复 |
| [loss.py](initial_placement/experiments/versions/v005_neural_physics/loss.py) | 监督与几何课程、四步可微分离松弛训练目标 |
| [my_optimizer.py](initial_placement/experiments/versions/v005_neural_physics/my_optimizer.py) | 权重加载和官方 MyOptimizer.solve 接口 |
| [continuous.py](initial_placement/experiments/versions/v005_neural_physics/continuous.py) | Numba 解析梯度与分阶段 L-BFGS-B 中心/形状优化 |
| [geometry.py](initial_placement/experiments/versions/v005_neural_physics/geometry.py) | 相容共享形状、组树、非负输出和硬合法检查 |
| [conic.py](initial_placement/experiments/versions/v005_neural_physics/conic.py) | 共享宽高、精确面积锥与位置联合合法化 |
| [topology.py](initial_placement/experiments/versions/v005_neural_physics/topology.py) | 同轴非重叠 DAG 的精确传递边约简 |
| [kernels.py](initial_placement/experiments/versions/v005_neural_physics/kernels.py) | 向量化分离选择、非负扫描线和输入成本代理 |
| [legalize.py](initial_placement/experiments/versions/v005_neural_physics/legalize.py) | 单次/自适应多初值调度、锥规划层次和最终输出 |
| [contact_repair.py](initial_placement/experiments/versions/v005_neural_physics/contact_repair.py) | 保持硬约束与非负坐标的短程分组接触修复 |
| [DESIGN.md](initial_placement/experiments/versions/v005_neural_physics/DESIGN.md) | 本版本算法、来源、约束处理与局限 |
| [MODEL.json](initial_placement/experiments/versions/v005_neural_physics/MODEL.json) | 验收前冻结的源码/校准/权重指纹与内部检查 |
| [PROXY_CALIBRATION.json](initial_placement/experiments/versions/v005_neural_physics/PROXY_CALIBRATION.json) | 200 个训练布局的代理线距和填充率标定 |
| [INITIALIZATION.json](initial_placement/experiments/versions/v005_neural_physics/INITIALIZATION.json) | 独立新进程模型加载及固定合成预编译时间 |
| [RESULTS.md](initial_placement/experiments/versions/v005_neural_physics/RESULTS.md) | 完整验收、评分公式各项、贡献分解与局限 |
| [score_breakdown.json](initial_placement/experiments/versions/v005_neural_physics/alpha_reference/score_breakdown.json) | 公式各项和时间分解 |
| [per_case.csv](initial_placement/experiments/versions/v005_neural_physics/alpha_reference/per_case.csv) | 逐例原始指标、基准、乘数与加权贡献 |
| `runs/<运行名>/config.json`、`summary.json`、`diagnostics.json` | 正式配置、结果及诊断，由索引进入 |
| [layout_refinement/README.md](layout_refinement/README.md) | 第二阶段接口约定 |
| [layout_refinement/model.py](layout_refinement/model.py) | 第二阶段候选收益网络 |
| [layout_refinement/train.py](layout_refinement/train.py) | 第二阶段独立训练入口 |

服务器的 `checkpoints/model.pt` 保存权重；`solutions.json`、`result.json`、`rescore.json`、`run.log` 保存坐标及完整验证产物。具体路径由第一阶段 README 列明。旧版本每个文件见 [project 文件树](../README.md)。

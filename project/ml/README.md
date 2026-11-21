# 两阶段学习求解器

第一阶段独立完成官方约束到合法布局，当前部署 **v008_guarded_polish**；第二阶段由其负责人维护，当前正式求解未接入第二阶段。

单 A100 完整公开 100 例全部硬合法且非负，重评分一致。**Alpha 官方历史时间参考估分 0.749228，本地 R=1 分 1.067816，solve 合计 54.02 秒**。参考估分不是榜单成绩。[全部指标与贡献](initial_placement/experiments/versions/v008_guarded_polish/RESULTS.md)

原 54,829,419 参数 Transformer 训练 56,000 例，沿用第 10 轮。本版用等价编译扫描线和参考值无关的局部 QP 接收判定改进；公开 100 例本地成本无一高于 v005，48 例改善。输出为原模块顺序 `list[(x,y,w,h)]`。当前没有新增神经梯度，历史选择偏差和回退尝试保留。

## 文件介绍

| 文件 | 内容 |
|---|---|
| [README.md](README.md) | 两阶段职责与导航 |
| [initial_placement/README.md](initial_placement/README.md) | 第一阶段具体文件、服务器产物和修改位置 |
| [fetch_transformer_data.py](initial_placement/fetch_transformer_data.py) | 原始分片下载与哈希 |
| [transformer_dataset.py](initial_placement/transformer_dataset.py) | 审计、划分和原始允许几何 |
| [train_transformer.py](initial_placement/train_transformer.py) | 单 GPU 训练与恢复 |
| [experiments/INDEX.md](initial_placement/experiments/INDEX.md) | 全部正式运行索引 |
| [input.py](initial_placement/experiments/versions/v008_guarded_polish/input.py) | 模块/引脚/约束组 token、连线和同组关系编码 |
| [model.py](initial_placement/experiments/versions/v008_guarded_polish/model.py) | 12 层关系编码器、4 层模块查询解码器及预测头 |
| [output.py](initial_placement/experiments/versions/v008_guarded_polish/output.py) | 面积与共享形状解码，恢复固定/预放置几何 |
| [loss.py](initial_placement/experiments/versions/v008_guarded_polish/loss.py) | 原训练监督、几何课程与四步可微位移目标 |
| [my_optimizer.py](initial_placement/experiments/versions/v008_guarded_polish/my_optimizer.py) | 原权重加载、初始化及官方 solve 接口，调用保护精修 |
| [continuous.py](initial_placement/experiments/versions/v008_guarded_polish/continuous.py) | 原 L-BFGS-B 中心及共享形状优化 |
| [geometry.py](initial_placement/experiments/versions/v008_guarded_polish/geometry.py) | 共享形状、组树、量化与硬合法检查 |
| [conic.py](initial_placement/experiments/versions/v008_guarded_polish/conic.py) | 原两轮位置/形状联合面积锥合法化 |
| [topology.py](initial_placement/experiments/versions/v008_guarded_polish/topology.py) | 同轴分离 DAG 的传递边约简 |
| [kernels.py](initial_placement/experiments/versions/v008_guarded_polish/kernels.py) | 缓存质量统计与几何方向选择，导入编译扫描线 |
| [scanline.py](initial_placement/experiments/versions/v008_guarded_polish/scanline.py) | 与 v005 决策逐位一致的 Numba 扫描线 |
| [legalize.py](initial_placement/experiments/versions/v008_guarded_polish/legalize.py) | 原 v005 候选生成、并行搜索、选择与检查 |
| [contact_repair.py](initial_placement/experiments/versions/v008_guarded_polish/contact_repair.py) | 原分组接触的短程平移修复 |
| [polish.py](initial_placement/experiments/versions/v008_guarded_polish/polish.py) | 固定尺寸热启动 QP、原始指标和参考值无关保护判定 |
| [DESIGN.md](initial_placement/experiments/versions/v008_guarded_polish/DESIGN.md) | 算法、质量上界证明、计时与局限 |
| [MODEL.json](initial_placement/experiments/versions/v008_guarded_polish/MODEL.json) | 公开验收前的源码/权重/校准/预算冻结 |
| [PROXY_CALIBRATION.json](initial_placement/experiments/versions/v008_guarded_polish/PROXY_CALIBRATION.json) | 原训练 200 例校准，未使用 v007 岭回归代理 |
| [INTERNAL_EVIDENCE.json](initial_placement/experiments/versions/v008_guarded_polish/INTERNAL_EVIDENCE.json) | 内部试验与 108 个检查任务的逐例不退化审计 |
| [QUALITY_AUDIT.json](initial_placement/experiments/versions/v008_guarded_polish/QUALITY_AUDIT.json) | 公开 100 例逐例不退化检查，48 例改善 |
| [SCANLINE_BENCHMARK.json](initial_placement/experiments/versions/v008_guarded_polish/SCANLINE_BENCHMARK.json) | 扫描线逐位等价与约 32 倍合成微基准 |
| [PROFILE.json](initial_placement/experiments/versions/v008_guarded_polish/PROFILE.json) | 内部同步阶段及 7.34 秒新进程初始化 |
| [PROFILE_DETAILED.json](initial_placement/experiments/versions/v008_guarded_polish/PROFILE_DETAILED.json) | 补充精修独立阶段计时，不用于正式分数 |
| [RESULTS.md](initial_placement/experiments/versions/v008_guarded_polish/RESULTS.md) | 正式验收、全部公式项及失败尝试 |
| [score_breakdown.json](initial_placement/experiments/versions/v008_guarded_polish/alpha_reference/score_breakdown.json) | 分数各项与贡献 |
| [per_case.csv](initial_placement/experiments/versions/v008_guarded_polish/alpha_reference/per_case.csv) | 100 例原始指标、参考、R/T 和权重 |
| `runs/<运行名>/config.json`、`summary.json`、`diagnostics.json` | 正式配置、结果和诊断，由索引进入 |
| [layout_refinement/README.md](layout_refinement/README.md) | 第二阶段接口 |
| [layout_refinement/model.py](layout_refinement/model.py) | 第二阶段候选收益网络 |
| [layout_refinement/train.py](layout_refinement/train.py) | 第二阶段独立训练入口 |

服务器保存 `checkpoints/model.pt` 和原训练 `model.training.json`；`solutions.json/result.json/rescore.json/run.log` 保存完整坐标与验证产物。具体路径见第一阶段 README。各历史版本每个文件见 [project 文件树](../README.md)。

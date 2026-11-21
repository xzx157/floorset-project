# 第一阶段布局生成

当前部署 **v005_neural_physics**：官方条件 → Transformer → 初始矩形 → 连续中心/形状优化 → 二阶锥合法化 → 原模块顺序 `(x,y,w,h)`。网络 54,829,419 参数，沿用单张 A100 上原第 10 轮权重，没有新增梯度训练。

完整公开 100 例（21～120 模块）全部通过官方检查和坐标重评分，且 100/100 非负。**官方 Alpha 历史逐例时间参考估分 0.779486**，达到 ≤0.8 目标；**官方本地 R=1 分 1.099050**；solve 合计 **58.22 秒**。参考估分不是组织方榜单成绩。[详细指标与分数贡献](experiments/versions/v005_neural_physics/RESULTS.md)

训练 56,000 例；内部留出排除 448 个共享参考几何后为 10,752 例。公开集从未参与梯度更新，本轮不用于选权重或调参。旧 v003 的公开调参偏差仍保留；旧 v004 有 97 例负坐标，只通过本地检查器，不能称为完全符合 Q19。[数据协议](../../docs/DATA_PROTOCOL.md)

## 文件介绍

| 文件 | 职责 |
|---|---|
| [README.md](README.md) | 阶段入口、具体文件与修改方向 |
| [fetch_transformer_data.py](fetch_transformer_data.py) | 固定版本原始分片下载与 SHA-256 |
| [transformer_dataset.py](transformer_dataset.py) | 审计清单绑定、干净划分与监督样本 |
| [train_transformer.py](train_transformer.py) | 单 GPU BF16 训练、内部验证与恢复 |
| [experiments/INDEX.md](experiments/INDEX.md) | 各版本不可覆盖的正式验收索引 |
| [conic.py](experiments/versions/v005_neural_physics/conic.py) | 共享宽高、精确面积锥与位置联合合法化 |
| [contact_repair.py](experiments/versions/v005_neural_physics/contact_repair.py) | 保持硬约束与非负坐标的短程分组接触修复 |
| [continuous.py](experiments/versions/v005_neural_physics/continuous.py) | Numba 解析梯度与分阶段 L-BFGS-B 中心/形状优化 |
| [DESIGN.md](experiments/versions/v005_neural_physics/DESIGN.md) | 本版本算法、来源、约束处理与局限 |
| [geometry.py](experiments/versions/v005_neural_physics/geometry.py) | 相容共享形状、组树、非负输出和硬合法检查 |
| [INITIALIZATION.json](experiments/versions/v005_neural_physics/INITIALIZATION.json) | 独立新进程模型加载及固定合成预编译时间 |
| [input.py](experiments/versions/v005_neural_physics/input.py) | 官方条件、token 与连线/约束关系编码 |
| [kernels.py](experiments/versions/v005_neural_physics/kernels.py) | 向量化分离选择、非负扫描线和输入成本代理 |
| [legalize.py](experiments/versions/v005_neural_physics/legalize.py) | 单次/自适应多初值调度、锥规划层次和最终输出 |
| [loss.py](experiments/versions/v005_neural_physics/loss.py) | 监督与几何课程、四步可微分离松弛训练目标 |
| [MODEL.json](experiments/versions/v005_neural_physics/MODEL.json) | 验收前冻结的源码/校准/权重指纹与内部检查 |
| [model.py](experiments/versions/v005_neural_physics/model.py) | 12 层关系编码器、4 层查询解码器和预测头 |
| [my_optimizer.py](experiments/versions/v005_neural_physics/my_optimizer.py) | 权重加载和官方 MyOptimizer.solve 接口 |
| [output.py](experiments/versions/v005_neural_physics/output.py) | 面积/宽高比解码、共享同形尺寸、固定几何恢复 |
| [PROXY_CALIBRATION.json](experiments/versions/v005_neural_physics/PROXY_CALIBRATION.json) | 200 个训练布局的代理线距和填充率标定 |
| [RESULTS.md](experiments/versions/v005_neural_physics/RESULTS.md) | 完整验收、评分公式各项、贡献分解与局限 |
| [topology.py](experiments/versions/v005_neural_physics/topology.py) | 同轴非重叠 DAG 的精确传递边约简 |
| [score_breakdown.json](experiments/versions/v005_neural_physics/alpha_reference/score_breakdown.json) | 总分、各因子、时间和贡献分解 |
| [per_case.csv](experiments/versions/v005_neural_physics/alpha_reference/per_case.csv) | 100 例绝对指标、参考值、R/T、权重与贡献 |
| [config.json](experiments/versions/v005_neural_physics/runs/v005_neural_physics__my_optimizer__cases_all100__20261121_142558_119849_seed20261011/config.json) | 运行命令、环境、数据/源码/权重指纹 |
| [summary.json](experiments/versions/v005_neural_physics/runs/v005_neural_physics__my_optimizer__cases_all100__20261121_142558_119849_seed20261011/summary.json) | 本地成本、可行性、solve 时间与重评分状态 |
| [diagnostics.json](experiments/versions/v005_neural_physics/runs/v005_neural_physics__my_optimizer__cases_all100__20261121_142558_119849_seed20261011/diagnostics.json) | 官方逐例线长、面积及违反数 |
| [v004 DATA_AUDIT.json](experiments/versions/v004_compact/DATA_AUDIT.json) | 本版沿用的数据审计摘要 |
| [v004 CLEAN_SELECTION.json](experiments/versions/v004_compact/CLEAN_SELECTION.json) | 第 9/10 轮在全部干净内部集上的复核 |

v003/v004 作为不可变历史对照；它们的每个文件由 [project 文件树](../../README.md)列明，不修改历史 Python 或权重。

以下文件仅在服务器课程目录，不提交 Git；相对路径以本阶段为起点。

| 文件 | 内容 |
|---|---|
| `data/transformer/manifest.json`、`worker_*/layouts_*.th` | 原始 600 分片及来源指纹 |
| `data/transformer/split_audit.json` | 共享几何排除与公开精确重复检查 |
| `experiments/versions/v005_neural_physics/checkpoints/model.pt` | 第 10 轮权重，与 v004 权重同 SHA |
| `runs/<运行名>/solutions.json` | 原模块顺序的最终矩形坐标 |
| 同目录 `result.json`、`rescore.json`、`run.log` | 完整官方结果、重评分和日志 |
| `experiments/benchmarks/v005-raw-check24/report.json` | 干净内部原始任务检查与指纹 |
| `experiments/benchmarks/v005-check24/report.json` | 明确变换 MIB 输入的内部任务检查，与官方任务区分 |
| 课程目录 `artifacts/training-resume/manifest.json`、`source/.../train_transformer.py`、`checkpoints/last.pt` | 原训练来源与恢复状态 |

## 后续修改与复现

网络结构改新版本 `input.py/model.py`，使几何修复参与训练目标改 `loss.py`；降低边界/分组违反改 `continuous.py/conic.py/legalize.py/contact_repair.py`，拓扑与稀疏效率改 `topology.py/kernels.py`。已归档源码、校准和权重保持不变，继续实验新建下一版本。第二阶段由其负责人维护。

训练来源和单 A100 环境见 [训练指南](../../docs/TRANSFORMER_TRAINING.md)，官方输入和统一验收命令见 [GUIDE](../../GUIDE.md)，计时与 Alpha 时间重算见 [评分说明](../../docs/TIMING_AND_SCORING.md)。本版所有时间项均到下限时仍为 0.769335，后续主要提升空间是软约束和布局质量。

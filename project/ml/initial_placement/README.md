# 第一阶段布局生成

当前部署 **v008_guarded_polish**：官方条件 → Transformer → 连续中心/形状优化 → 面积锥合法化 → 编译扫描线及有保护局部精修 → 原编号 `(x,y,w,h)`。输入、网络、输出分文件，第二阶段保持独立。

完整公开 100 例全部硬合法且非负，保存坐标后官方重评分一致。**Alpha 官方历史逐例时间参考估分 0.749228；官方本地 R=1 分 1.067816；完整 solve 54.02 秒**。参考估分不是组织方榜单成绩。[公式各项与全部结果](experiments/versions/v008_guarded_polish/RESULTS.md)

本版保留 v005 的生成过程，将扫描线编译为逐位等价实现，最后只接受满足参考值无关质量保护条件的 QP 调整。公开逐例审计中 **100 例成本均未高于 v005，48 例改善**。额外时间仍实际计分，不把质量保护当成总分或全局最优保证。

原 Transformer 有 54,829,419 参数，单 A100 训练 56,000 例，沿用第 10 轮，无新增神经梯度。本轮试验过的 v007 岭回归代理只用训练集拟合；当前部署沿用原校准。内部验证审计后为 10,752 例。公开从未进入梯度或代理拟合，反复版本比较仍有选择偏差。[数据协议](../../docs/DATA_PROTOCOL.md)

## 文件介绍

| 文件 | 职责 |
|---|---|
| [README.md](README.md) | 本阶段入口、文件职责与修改位置 |
| [fetch_transformer_data.py](fetch_transformer_data.py) | 固定版本原始分片下载和 SHA-256 |
| [transformer_dataset.py](transformer_dataset.py) | 审计绑定、干净划分和按位保留允许几何 |
| [train_transformer.py](train_transformer.py) | 单 GPU BF16 训练、内部验证和恢复 |
| [experiments/INDEX.md](experiments/INDEX.md) | 全部正式运行，不覆盖回退记录 |
| [input.py](experiments/versions/v008_guarded_polish/input.py) | 模块/引脚/约束组 token、连线和同组关系编码 |
| [model.py](experiments/versions/v008_guarded_polish/model.py) | 12 层关系编码器、4 层模块查询解码器及预测头 |
| [output.py](experiments/versions/v008_guarded_polish/output.py) | 面积与共享形状解码，恢复固定/预放置几何 |
| [loss.py](experiments/versions/v008_guarded_polish/loss.py) | 原训练监督、几何课程与四步可微位移目标 |
| [my_optimizer.py](experiments/versions/v008_guarded_polish/my_optimizer.py) | 原权重加载、初始化及官方 solve 接口，调用保护精修 |
| [continuous.py](experiments/versions/v008_guarded_polish/continuous.py) | 原 L-BFGS-B 中心及共享形状优化 |
| [geometry.py](experiments/versions/v008_guarded_polish/geometry.py) | 共享形状、组树、量化与硬合法检查 |
| [conic.py](experiments/versions/v008_guarded_polish/conic.py) | 原两轮位置/形状联合面积锥合法化 |
| [topology.py](experiments/versions/v008_guarded_polish/topology.py) | 同轴分离 DAG 的传递边约简 |
| [kernels.py](experiments/versions/v008_guarded_polish/kernels.py) | 缓存质量统计与几何方向选择，导入编译扫描线 |
| [scanline.py](experiments/versions/v008_guarded_polish/scanline.py) | 与 v005 决策逐位一致的 Numba 扫描线 |
| [legalize.py](experiments/versions/v008_guarded_polish/legalize.py) | 原 v005 候选生成、并行搜索、选择与检查 |
| [contact_repair.py](experiments/versions/v008_guarded_polish/contact_repair.py) | 原分组接触的短程平移修复 |
| [polish.py](experiments/versions/v008_guarded_polish/polish.py) | 固定尺寸热启动 QP、原始指标和参考值无关保护判定 |
| [DESIGN.md](experiments/versions/v008_guarded_polish/DESIGN.md) | 算法、质量上界证明、计时与局限 |
| [MODEL.json](experiments/versions/v008_guarded_polish/MODEL.json) | 公开验收前的源码/权重/校准/预算冻结 |
| [PROXY_CALIBRATION.json](experiments/versions/v008_guarded_polish/PROXY_CALIBRATION.json) | 原训练 200 例校准，未使用 v007 岭回归代理 |
| [INTERNAL_EVIDENCE.json](experiments/versions/v008_guarded_polish/INTERNAL_EVIDENCE.json) | 内部试验与 108 个检查任务的逐例不退化审计 |
| [QUALITY_AUDIT.json](experiments/versions/v008_guarded_polish/QUALITY_AUDIT.json) | 公开 100 例逐例不退化检查，48 例改善 |
| [SCANLINE_BENCHMARK.json](experiments/versions/v008_guarded_polish/SCANLINE_BENCHMARK.json) | 扫描线逐位等价与约 32 倍合成微基准 |
| [PROFILE.json](experiments/versions/v008_guarded_polish/PROFILE.json) | 内部同步阶段及 7.34 秒新进程初始化 |
| [PROFILE_DETAILED.json](experiments/versions/v008_guarded_polish/PROFILE_DETAILED.json) | 补充精修独立阶段计时，不用于正式分数 |
| [RESULTS.md](experiments/versions/v008_guarded_polish/RESULTS.md) | 正式验收、全部公式项及失败尝试 |
| [score_breakdown.json](experiments/versions/v008_guarded_polish/alpha_reference/score_breakdown.json) | 总分、各因子、计时与贡献 |
| [per_case.csv](experiments/versions/v008_guarded_polish/alpha_reference/per_case.csv) | 每例绝对指标、参考值、R/T、权重与贡献 |
| [config.json](experiments/versions/v008_guarded_polish/runs/v008_guarded_polish__my_optimizer__cases_all100__20261121_162103_504206_seed20261011/config.json) | 原始命令、环境及数据/源码/权重指纹 |
| [summary.json](experiments/versions/v008_guarded_polish/runs/v008_guarded_polish__my_optimizer__cases_all100__20261121_162103_504206_seed20261011/summary.json) | 每例本地成本、solve 时间与验收状态 |
| [diagnostics.json](experiments/versions/v008_guarded_polish/runs/v008_guarded_polish__my_optimizer__cases_all100__20261121_162103_504206_seed20261011/diagnostics.json) | 官方逐例线长、面积与硬软违反 |
| [v004 DATA_AUDIT.json](experiments/versions/v004_compact/DATA_AUDIT.json) | 样本级重复审计及 448 例共享几何排除 |
| [v004 CLEAN_SELECTION.json](experiments/versions/v004_compact/CLEAN_SELECTION.json) | 第 9/10 轮在全部干净内部集的复核 |
| [v006 RESULTS.md](experiments/versions/v006_constraint_polish/RESULTS.md) | 移动框/L1 组合的公开回退，参考分 0.812247 |
| [v007 RESULTS.md](experiments/versions/v007_budget_proxy/RESULTS.md) | 成本代理/预算组合的公开回退，参考分 0.791360 |
| [v009 RESULTS.md](experiments/versions/v009_guarded_continuation/RESULTS.md) | 继续精修收益不足，未进行公开验收 |

历史 v003～v007、v009 的全部具体文件见 [project 文件树](../../README.md)，已归档算法和权重保持原样。

仅服务器保存的大文件，相对路径以本阶段为起点：

| 文件 | 内容 |
|---|---|
| `data/transformer/manifest.json`、`worker_*/layouts_*.th` | 原始 600 分片及来源/哈希 |
| `data/transformer/split_audit.json` | 共享几何排除与公开精确重复审计 |
| `experiments/versions/v008_guarded_polish/checkpoints/model.pt` | 第 10 轮权重，与 v005 同 SHA |
| `runs/<运行名>/solutions.json` | 原模块编号的最终矩形 |
| 同目录 `result.json`、`rescore.json`、`run.log` | 完整结果、重评分及日志 |
| `experiments/benchmarks/v008-final-original48/report.json` | 48 个内部原始任务成对检查 |
| `experiments/benchmarks/v008-final-compatible48/report.json` | 48 个显式 MIB 分拆变体检查 |
| `experiments/benchmarks/v008-mib-stress12/report.json` | 12 个按输入相同面积建立 MIB 的压力任务 |
| `v004_compact/checkpoints/model.training.json` | 原训练完整记录 |
| 课程目录 `artifacts/training-resume/manifest.json`、`source/.../train_transformer.py`、`checkpoints/last.pt` | 原训练源码、命令和恢复状态 |

## 后续修改与复现

| 目标 | 修改位置（先建新版本） |
|---|---|
| 改善神经初值与约束表示 | `input.py/model.py/output.py/loss.py` |
| 改善形状与分离拓扑 | `continuous.py/conic.py/geometry.py/kernels.py`；方向头目前主要保留接口 |
| 改善局部边界/接触 | `polish.py`；保留硬检查和参考值无关接收条件 |
| 继续加速 | `scanline.py/topology.py` 和同步阶段审计；局部微基准不代表总加速 |
| 扩充训练数据 | `fetch_transformer_data.py/transformer_dataset.py`，先完成划分审计 |
| 接入后续优化 | 向第二阶段传递原约束与矩形，由该阶段负责人维护 |

原搜索仍有额外原点约束，精修固定尺寸和局部拓扑，不能证明全局最优。软墙钟预算会使部分 QP 候选随负载变化。当前时间项已很接近下限，主要提升空间是布局质量而非神经网络吞吐。

单 A100 复现见 [训练指南](../../docs/TRANSFORMER_TRAINING.md)，接口和统一验收见 [GUIDE](../../GUIDE.md)，官方 Alpha 时间重算见 [评分说明](../../docs/TIMING_AND_SCORING.md)。

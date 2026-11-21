# 第一阶段布局生成

当前版本为 `v004_compact`：官方约束 → Transformer → 形状解码 → 合法化 → 按原编号排列的 `(x,y,w,h)`。

模型有 **54,829,419** 个参数，在单张 A100 80GB 上用 **56,000** 个原始布局训练。完整官方公开验证共 100 例，覆盖 21～120 模块；A100 推理本地加权成本（R=1） **1.669295**，100/100 可行，保存坐标后重评分一致。本轮权重仅按内部留出损失选择，公开验证只作冻结后的验收。旧 v003 的公开验证调参历史保留说明，尚无隐藏测试结论。[评测索引](experiments/INDEX.md)

## 文件介绍

版本源码统一位于 `experiments/versions/v004_compact/`。

| 文件 | 职责 |
|---|---|
| [README.md](README.md) | 本阶段入口、文件职责和修改位置 |
| [fetch_transformer_data.py](fetch_transformer_data.py) | 下载多规模原始分片，固定版本并保存 SHA-256 |
| [transformer_dataset.py](transformer_dataset.py) | 校验分片、分片级划分及构造监督样本 |
| [train_transformer.py](train_transformer.py) | 单 GPU BF16 训练、内部验证、早停与恢复 |
| [experiments/INDEX.md](experiments/INDEX.md) | 正式验证记录 |
| [DESIGN.md](experiments/versions/v004_compact/DESIGN.md) | 当前架构和合法化原理 |
| [MODEL.json](experiments/versions/v004_compact/MODEL.json) | 参数量、数据划分、训练来源、权重哈希和最终结果 |
| [DATA_AUDIT.json](experiments/versions/v004_compact/DATA_AUDIT.json) | 样本级审计及共享几何排除 |
| [CLEAN_SELECTION.json](experiments/versions/v004_compact/CLEAN_SELECTION.json) | 10,752 例干净内部集的第 9、10 轮复核 |
| [input.py](experiments/versions/v004_compact/input.py) | 模块、引脚和约束组 token、关系偏置、MIB 共享形状条件 |
| [model.py](experiments/versions/v004_compact/model.py) | 12 层编码器、4 层解码器及中心、形状、方向、接触预测头 |
| [output.py](experiments/versions/v004_compact/output.py) | 根据面积及宽高比恢复矩形，共享同形尺寸、恢复固定几何 |
| [loss.py](experiments/versions/v004_compact/loss.py) | 监督与几何课程损失、四步可微分离松弛 |
| [flexible.py](experiments/versions/v004_compact/flexible.py) | 边界角色方向和共享对数宽高比的逐次投影 |
| [legalize.py](experiments/versions/v004_compact/legalize.py) | 可行种子、稀疏投影、候选比较、精度处理和最终检查 |
| [contact_repair.py](experiments/versions/v004_compact/contact_repair.py) | 平移连通分量修复分组接触，保留尺寸与预放置 |
| [kernels.py](experiments/versions/v004_compact/kernels.py) | 批量扫描线、方向选择和缓存的质量统计 |
| [compact.py](experiments/versions/v004_compact/compact.py) | 活跃集 IRLS-QP 线长及面积紧凑化 |
| [my_optimizer.py](experiments/versions/v004_compact/my_optimizer.py) | 加载权重并提供官方 `MyOptimizer.solve()` |

正式运行目录为 `experiments/versions/v004_compact/runs/v004_compact__my_optimizer__cases_all100__20261121_124514_622382_seed20261011/`。

| 文件 | 职责 |
|---|---|
| [config.json](experiments/versions/v004_compact/runs/v004_compact__my_optimizer__cases_all100__20261121_124514_622382_seed20261011/config.json) | 数据、代码与权重指纹、命令和环境 |
| [summary.json](experiments/versions/v004_compact/runs/v004_compact__my_optimizer__cases_all100__20261121_124514_622382_seed20261011/summary.json) | 100 例成本、可行性、耗时和重评分一致性 |
| [diagnostics.json](experiments/versions/v004_compact/runs/v004_compact__my_optimizer__cases_all100__20261121_124514_622382_seed20261011/diagnostics.json) | 逐例线长、面积和约束违反 |

以下大文件保存在服务器课程目录，不提交 Git。相对路径以本阶段为起点。

| 文件 | 职责 |
|---|---|
| `data/transformer/manifest.json` | 600 个原始分片的来源、规模和哈希 |
| `data/transformer/worker_*/layouts_*.th` | 原始七字段分片 |
| `experiments/versions/v004_compact/checkpoints/model.pt` | 最终第 10 轮配置和权重 |
| 同目录 `model.training.json` | 完整训练记录与部署来源 |
| `runs/<运行名>/solutions.json` | 最终原始规模矩形坐标 |
| `runs/<运行名>/result.json` | 完整官方结果 |
| `runs/<运行名>/rescore.json` | 保存坐标后的官方重评分 |
| `runs/<运行名>/run.log` | 求解与验证日志 |

第 10 轮恢复状态及训练时真实源码另存课程目录 `artifacts/training-resume/`。训练与 A100 复现见 [训练指南](../../docs/TRANSFORMER_TRAINING.md)。

## 实现与后续修改

模型只读取官方允许的几何：固定模块宽高、预放置模块全部坐标；自由模块参考坐标仅作为训练标签。五列约束同时进入特征与关系结构，兼容 MIB 组共享实际宽高。网络预测中心、宽高比、分离方向及接触得分。合法化采用边界角色拓扑、可变形投影及分组接触修复，优先满足面积、不重叠和不可变几何。

| 后续目标 | 修改位置 |
|---|---|
| 改进关系建模与预测 | 新版本 `input.py`、`model.py` |
| 减少合法化移动 | 新版本 `loss.py` 的位移与接触目标 |
| 改善面积、边界与分组 | 新版本 `flexible.py`、`legalize.py`、`contact_repair.py` |
| 增加数据 | `fetch_transformer_data.py`、`transformer_dataset.py` |
| 接入第二阶段 | 向 [布局改进阶段](../layout_refinement/README.md)传递原约束与输出矩形 |

正式源码与权重受指纹保护。继续实验应复制当前 Python 文件与 DESIGN 到新版本，使用 `train_transformer.py --version <新版本>`；不复制旧的 `runs/`、`checkpoints/`。第二阶段由其负责人维护。

与 v003 相比，本轮官方本地成本由 1.853016 降至 1.669295，100 例 solve 合计由 302.28 秒缩短至 221.56 秒；两版均 100/100 可行。初始化单列，正式比赛时间中位数仍未知。[评分与计时口径](../../docs/TIMING_AND_SCORING.md)。

内部原留出 11,200 例发现 448 个共享参考布局，现已从验证索引中排除，干净内部集为 10,752 例。第 10 轮经完整干净集复核仍胜于第 9 轮；生产权重和公开验收输出未变。原训练指标与旧内部 24 例的独立性限制见[数据协议](../../docs/DATA_PROTOCOL.md)。

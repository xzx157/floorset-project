# 数据隔离与事后审计

## 当前划分

| 数据 | 布局数 | 用途 |
|---|---:|---|
| 原始下载 | 67,200 | 保留全部原始分片和哈希 |
| 训练 | 56,000 | 原训练的梯度更新 |
| 原内部留出 | 11,200 | 历史按分片哈希留出，其中部分参考几何与训练重复 |
| 从内部验证排除 | 448 | 连线、约束虽不同，但参考矩形集合已在训练出现 |
| 干净内部留出 | **10,752** | 当前内部验证和检查点复核，不更新权重 |
| 官方公开验证 | 100 | 最终验收，不进入训练或当前权重选择 |

原始数据没有删除。排除清单绑定原始 manifest 的 SHA-256，数据加载器检查清单、拒绝过期清单，并屏蔽相应内部验证索引。训练集合保持原 56,000 例。被屏蔽样本来自规模 42、66、79、100 的内部分片，当前干净内部集覆盖 96 个规模；公开验收仍覆盖全部 21～120 模块。

## 审计发现与限制

600 个分片的训练/内部留出文件哈希不重叠，但不同文件可重复参考矩形，说明仅按文件哈希拆分不够。共享几何样本的连线和约束不同，因此不是字节相同的输入；为避免利用已见目标布局评估泛化，仍将它们全部从内部验证排除。

逐样本审计了 56,000 个训练布局和 11,200 个原内部布局。与公开 100 例比较时，没有发现完全相同的面积向量或参考矩形集合。参考矩形先转统一浮点表示、规范零值并排序，允许模块排列不同。这是精确重复检查，不声称覆盖近似相同或平移/旋转同构布局。

公开验证文件从未进入训练 DataLoader 或反向传播。旧 v003 曾用于合法化调参和第 9 轮选择，这项历史偏差无法靠改文档消除，必须保留说明。原训练内部损失也受到共享参考布局的影响，应作为历史指标，不能当作严格无泄漏泛化结果。

## 检查点复核

本轮在审计后预先固定规则：对原第 9、10 轮权重计算全部 10,752 个干净内部布局的固定目标损失，选损失较低者。脚本运行于 inference_mode，梯度更新为零，不读取公开验证。

| 原检查点 | 干净内部损失 ↓ |
|---|---:|
| 第 9 轮 | 0.0713449970 |
| 第 10 轮 | **0.0711204741** |

复核结果仍为第 10 轮，因此已验收的 v004 权重、算法和公开验证输出均未更改，未用公开得分反馈调整。完整公开本地分 1.669295、100/100 可行仍对应同一组权重和代码。

原 24 例内部对比有 4 个规模 100 样本属于共享几何，保留为历史功能/耗时比较，不再称为干净泛化证据。后续对比用 21、40、60、80、101、120 模块的干净内部样本。

## 文件介绍

| 文件 | 职责 |
|---|---|
| [audit_data_split.py](../scripts/audit_data_split.py) | 原始分片校验、公开精确重复检查与内部几何重叠排除清单 |
| [transformer_dataset.py](../ml/initial_placement/transformer_dataset.py) | 绑定审计清单，屏蔽共享几何，拒绝未知 split 与过期清单 |
| [select_checkpoint.py](../scripts/select_checkpoint.py) | 预先记录选择规则，仅在完整干净内部集复核候选权重 |
| [benchmark_holdout.py](../scripts/benchmark_holdout.py) | 使用同一干净划分比较布局与时间 |
| [test_data_split.py](../tests/test_data_split.py) | 排除索引、生效划分、过期清单和公开重复阻断测试 |
| [DATA_AUDIT.json](../ml/initial_placement/experiments/versions/v004_compact/DATA_AUDIT.json) | 审计摘要、原始 manifest 指纹与排除数量 |
| [CLEAN_SELECTION.json](../ml/initial_placement/experiments/versions/v004_compact/CLEAN_SELECTION.json) | 预先声明的准则、候选哈希及完整干净内部损失 |
| `data/transformer/split_audit.json` | 服务器上的完整报告和逐样本排除清单，不提交 Git |

## 训练前置步骤

从仓库根目录、使用课程环境执行：

```bash
"$PYTHON" -B project/ml/initial_placement/fetch_transformer_data.py --mirror --shards-per-scale 6
"$PYTHON" -B project/scripts/audit_data_split.py \
  --output project/ml/initial_placement/data/transformer/split_audit.json
"$PYTHON" -B project/ml/initial_placement/train_transformer.py --version <新版本名>
```

已有有效清单可直接使用；改变原始 manifest 后，将旧清单归档并重新审计，工具不会覆盖旧报告。历史恢复源码用于追溯原实验；正式新训练应使用当前加载器及干净划分。不得把公开验证作为训练样本、梯度目标或本轮检查点选择依据。

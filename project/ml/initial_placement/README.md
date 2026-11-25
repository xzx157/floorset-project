# 第一阶段：约束到合法布局

当前保留v020_refined_reference。其输入、神经网络、输出分别位于input.py、model.py、output.py；本阶段同时完成全部合法化与精修。公开100例均硬合法、非负且重评分一致，本地分1.042542，Alpha历史时间参考0.739267。完整原理与限制见[最终说明](../../docs/FINAL_REPORT.md)，命令见[运行指南](../../GUIDE.md)。

最终权重下载与校验见[CHECKPOINT.md](experiments/versions/v020_refined_reference/CHECKPOINT.md)。

## 文件介绍

| 文件 | 职责 |
|---|---|
| [CHECKPOINT.md](experiments/versions/v020_refined_reference/CHECKPOINT.md) | Release权重下载、安装及校验 |
| [CHECKPOINT.json](experiments/versions/v020_refined_reference/CHECKPOINT.json) | 资产URL、字节数和SHA |
| fetch_transformer_data.py | 固定原始分片下载及哈希 |
| transformer_dataset.py | 干净划分、审计绑定与允许几何 |
| train_transformer.py | 单GPU神经训练和恢复 |
| experiments/INDEX.md | 当前保留的正式运行索引 |
| [alpha_reference/per_case.csv](experiments/versions/v020_refined_reference/alpha_reference/per_case.csv) | 100例原始指标、参考和分数 |
| [alpha_reference/score_breakdown.json](experiments/versions/v020_refined_reference/alpha_reference/score_breakdown.json) | 完整公式项和时间贡献 |
| [conic.py](experiments/versions/v020_refined_reference/conic.py) | 位置/尺寸联合面积锥合法化 |
| [contact_repair.py](experiments/versions/v020_refined_reference/contact_repair.py) | 短程分组接触修复 |
| [continuous.py](experiments/versions/v020_refined_reference/continuous.py) | 中心/共享形状的连续优化 |
| [DESIGN.md](experiments/versions/v020_refined_reference/DESIGN.md) | 冻结设计原件 |
| [geometry.py](experiments/versions/v020_refined_reference/geometry.py) | 共享形状、固定几何恢复和硬检查 |
| [input.py](experiments/versions/v020_refined_reference/input.py) | 官方输入、模块/引脚/组token与关系编码 |
| [INTERNAL_EVIDENCE.json](experiments/versions/v020_refined_reference/INTERNAL_EVIDENCE.json) | 内部选型和代理训练摘要 |
| [kernels.py](experiments/versions/v020_refined_reference/kernels.py) | 线长、外框、软违反及关系内核 |
| [legalize.py](experiments/versions/v020_refined_reference/legalize.py) | 候选生成、调度、筛选与合法化 |
| [loss.py](experiments/versions/v020_refined_reference/loss.py) | 原监督、几何课程和位移损失 |
| [MODEL.json](experiments/versions/v020_refined_reference/MODEL.json) | 原源码/校准/权重冻结指纹 |
| [model.py](experiments/versions/v020_refined_reference/model.py) | 关系Transformer和预测头 |
| [my_optimizer.py](experiments/versions/v020_refined_reference/my_optimizer.py) | 官方MyOptimizer入口与完整第一阶段调度 |
| [neighborhood.py](experiments/versions/v020_refined_reference/neighborhood.py) | 联合形状/位置精修及代理成本取舍 |
| [output.py](experiments/versions/v020_refined_reference/output.py) | 中心、面积和共享形状解码 |
| [polish.py](experiments/versions/v020_refined_reference/polish.py) | 高精度固定形状QP |
| [PROFILE.json](experiments/versions/v020_refined_reference/PROFILE.json) | 历史初始化/阶段计时 |
| [proxy.py](experiments/versions/v020_refined_reference/proxy.py) | 输入特征和双参考成本预测 |
| [PROXY_CALIBRATION.json](experiments/versions/v020_refined_reference/PROXY_CALIBRATION.json) | 原校准与训练代理参数 |
| [QUALITY_AUDIT.json](experiments/versions/v020_refined_reference/QUALITY_AUDIT.json) | 逐例阶段成本审计 |
| [RESULTS.md](experiments/versions/v020_refined_reference/RESULTS.md) | 最终测量入口 |
| [runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/config.json](experiments/versions/v020_refined_reference/runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/config.json) | 正式配置和指纹 |
| [runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/diagnostics.json](experiments/versions/v020_refined_reference/runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/diagnostics.json) | 官方线长/面积和约束诊断 |
| [runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/summary.json](experiments/versions/v020_refined_reference/runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/summary.json) | 正式逐例成本与完整时间 |
| [scanline.py](experiments/versions/v020_refined_reference/scanline.py) | 编译扫描线候选 |
| [topology.py](experiments/versions/v020_refined_reference/topology.py) | 分离DAG传递约简 |

服务器额外保留checkpoints/model.pt、原始data/transformer/分片与split_audit.json，以及正式runs目录内solutions.json/result.json/rescore.json/run.log。权重和原始数据不提交Git。内部开发中间报告已清理；原证据摘要中的路径为历史标识。第二阶段未接入本次结果，保持独立。

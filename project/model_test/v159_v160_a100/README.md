# v159 / v160 单A100完整测评

冻结用户已提交的c0dce960版本，不重新训练或调参。完整官方公开100题，原始21～120模块；两线程、单张NVIDIA A10080GB PCIe、新进程及三轮完整轮换；全部原坐标保存并由原官方口径重评分。初始化另测，报告布局R=1、Alpha原时间、主时间估算及完整敏感性，时间因子单列。主时间估算继续使用Alpha逐题中位数×0.2610230631，参考时间合计121.135061秒，不是组织方最终中位数。

v160原始权重已随dbed71e提交发布并核验，10422字节，详见ASSET_PROVENANCE.json。v160依赖额外的原始larger12.npz（SHA858ae2c499695df8461538f6cfd070e5658baa077c8a4035ac55f8360b480060）。先运行v159/v156/v057阶段；获得匹配权重后，另跑v160/v159/v156阶段。v160与v159的结论采用第二阶段同批结果，不混用跨批时间。每批900次完整求解；若原权重缺失，不能用重训或替代文件冒充v160。

本轮使用GPU UUID GPU-c2c5e4f7-22e8-2a82-841a-5b2c9d208821（A10080GB PCIe），此前GPU已被其他计算任务使用。原生缓存保留，模型和后端与原A100环境一致。监控所选GPU外来计算进程；共享节点不保证其他CPU和IO资源独占。只新增测评证据，推荐入口的变更不属于本目录的自动操作。

## 当前测试结果

同批v159/v160各三轮完整100题，分别为 **15.908秒 / 16.003秒**；布局Cost为 **1.056334 / 1.055323**，主时间情景Cost为 **0.739721 / 0.739213**。v160布局和总分略低，耗时接近，平均多0.094秒；差距较小，不代表隐藏成绩或学习排序的单独优势。两批1800次均通过完整核验，部署入口仍由原SELECTED.json指定。

[完整汇总与逐批结果](RESULTS.md)。第二批v156有一轮28.071秒的较高耗时，全部保留，没有只挑较快轮次。各版三次新进程初始化另列。

## 复现

从仓库根目录，在原project/GUIDE.md定义的单A100、2线程、私有Clarabel0.11.1环境运行。原v020权重与v160的larger12.npz必须匹配PLAN.json。每次使用新批次名，不覆盖旧结果。

```bash
"$PYTHON" -B project/model_test/v159_v160_a100/run_a100.py --phase v159 --batch <新批次>
"$PYTHON" -B project/model_test/v159_v160_a100/summarize.py --batch <相同批次>
"$PYTHON" -B project/model_test/v159_v160_a100/init_audit.py --phase v159 --output project/model_test/v159_v160_a100/a100/<相同批次>/initialization.json
```

v160测评批次将phase改为v160并使用另一新批次；重新完整求解v159/v156对照。新机器需使用target35/check_backend.py生成自己的后端指纹，再传run_a100.py的--backend-env。

## 文件介绍

| 文件 | 内容 |
|---|---|
| RESULTS.md | 两批总体结论、同批直接比较与时间项 |
| RESULTS.json | 逐批汇总、初始化与同批版本比较指标 |
| README.md | 实验协议、原权重要求、设备变化和逐文件导航 |
| ASSET_PROVENANCE.json | 原训练权重的Git提交、blob、SHA和字节数，未重训或重打包 |
| HARDWARE.json | 当前CPU、GPU型号/UUID、驱动与CPU线程配置 |
| PLAN.json | 公开测试前固定的两阶段、版本、种子、GPU、权重SHA及条件 |
| run_a100.py | 验证原权重，冻结完整源码/数据/后端，三方案三轮完整测评与GPU监控 |
| summarize.py | 独立核算全部900例、坐标/原规模/原SHA与公式，同批逐题比较 |
| init_audit.py | 每版三次新进程构造、GPU显存和进程时间；不求布局 |
| job.py | 单GPU锁、后台任务状态、退出码及资源记录 |
| .gitignore | 原坐标、完整结果和日志保持在服务器 |
| a100/<批次>/config.json | 环境、完整运行顺序、实际源码/数据/权重与后端SHA |
| a100/<批次>/summary.json | 全部9次完整运行及其原产物SHA |
| a100/<批次>/comparison.json | 900例复核、均值/标准差、各同批版本比较 |
| a100/<批次>/per_case.csv | 每次逐题完整用时、布局及五种时间情景 |
| a100/<批次>/monitor.json | 所选GPU进程、状态及主机负载采样 |
| a100/<批次>/initialization.json | 每版三次新进程构造、显存及stderr |
| a100/<批次>/TIME_FACTORS.json | 逐轮Q/P/T、时间修正和时间下限权重 |
| a100/<批次>/SOURCE_AUDIT.json | 实测冻结字节与发布Git对象对应，旧目录脚本单列 |
| a100/<批次>/RESULTS.md | 该阶段完整结果、时间项及局限 |
| 各方案/a100/<批次>/round_*/evaluation_config.json | 原始官方命令 |
| 各轮/run/summary.json | 官方逐题成本、完整solve与原坐标重评分状态 |
| 各轮/run/diagnostics.json | 原评分器线长、面积及硬软违反 |
| 各轮/scores/score_breakdown.json、per_case.csv | 官方本地与原Alpha公式项 |
| 各轮/estimated_final/scenarios.json、per_case.csv | 五种时间分母的逐题估分 |
| 各轮/run/solutions.json、result.json、rescore.json | 服务器原坐标及原始结果，Git忽略 |
| runs/<任务>.log、*.exit.json、*.resources.jsonl | 服务器日志、明确退出状态及资源记录，Git忽略 |

本PLAN绑定本次hina的GPU2。换机器复现需复制为新的协议目录，更新GPU UUID与后端记录并使用新批次，历史协议与结果不覆盖。

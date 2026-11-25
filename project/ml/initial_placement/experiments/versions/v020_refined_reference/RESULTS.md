# 最终结果与证据

公开100例：本地R=1分 **1.0425415649**，官方Alpha历史逐例时间参考分 **0.7392665002**。100/100硬合法、非负且坐标重评分一致；0.7尚未达到。该结果来自2026-11-21冻结源码的一次完整验收，不是组织方榜单或隐藏测试成绩。

完整原理、训练隔离、评分、计时与局限见[最终说明](../../../../../docs/FINAL_REPORT.md)。[逐例CSV](alpha_reference/per_case.csv)与[公式指标JSON](alpha_reference/score_breakdown.json)保存全部指标。

## 文件介绍

DESIGN.md是验收前设计原件，MODEL.json保存原冻结指纹；INTERNAL_EVIDENCE.json保留内部选型和训练代理摘要，其中开发路径是历史标识，中间报告已清理；QUALITY_AUDIT.json是逐例阶段与旧版比较；PROFILE.json是历史内部计时。alpha_reference/保存汇总JSON和逐例CSV。runs/内config.json、summary.json、diagnostics.json保存配置、摘要和官方诊断；服务器同目录保留solutions.json、result.json、rescore.json、run.log作为原始验收证据。算法源码和校准没有修改。

# v029 接入验收

GroupFlow + v012 拓扑快筛的独立实验入口。[设计](DESIGN.md) · [内部质量对照](../../../../../docs/GUIDED_TOPOLOGY_EVALUATION_20261123.md)

冻结算法、配置和 v010 Actor 后，统一入口测试官方公开验证集 0 / 49 / 99：流程通过，3/3 硬合法，保存坐标重评分全部一致。

| 公开编号 | 模块数 | 官方本地 R=1 Cost ↓ | 完整 solve 秒数 |
|---:|---:|---:|---:|
| 0 | 21 | 1.420313 | 10.409 |
| 49 | 70 | 2.496861 | 12.117 |
| 99 | 120 | 4.023967 | 23.149 |

三题加权 Cost 为 3.999989，这是基本接入验收，不代表全 100 例质量。120 模块题耗尽二阶段预算后仅保留初始尺寸结果，没有新拓扑试探；完整 solve 还包括 GroupFlow。没有依据本次公开结果调整配置。

内部 12 题 × 两个种子的对照中，加权 Cost 相对原调度回退 0.3843%，尽管 15 组改善、7 组持平、2 组回退。因此本版不升级为默认质量推荐。输入代理与官方归一化的偏差仍需解决。

归档 [summary.json](runs/v029_guided_topology__my_optimizer__cases_0-49-99__20261123_165254_237277_seed20261011/summary.json) 的 SHA-256 为 `72d2360dcc00d0d18b9989dea40f198479d337aca7d2d327742fa786230c2f7a`；同目录 `config.json` 记录源码与权重，`diagnostics.json` 记录官方硬软指标，完整坐标、重评分和日志仅在本地。搜索及测试的来源指纹另见 [v012 VALIDATION](../../../../layout_refinement/experiments/versions/v012_budgeted_guided/VALIDATION.json)。

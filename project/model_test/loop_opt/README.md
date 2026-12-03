# A100 循环优化与复现

本轮固定质量参照 v057，允许官方 R=1 加权布局 Cost 均值增加不超过5%，同时要求主时间估算情景的含时总体 Cost 低于当前已验证最佳。该容差不能逐轮累积。全部布局必须硬合法、非负、保持原始规模并由原官方评分器重评分一致。目标、循环与停止条件见 [GOAL.md](GOAL.md)，完整算法与约束口径见 [METHOD.md](METHOD.md)。

最终采用 **v073**。v093在公开冻结三轮中布局Cost增加10.772%，未采用；`FINAL_SELECTION.json`仅记录公开前入围候选，实际采用见`project/ml/initial_placement/SELECTED.json`及批次`ADOPTION.json`。[最终结果](a100/final_loop_20261204_001813/RESULTS.md)。

主情景的逐例时间分母为 Alpha 中位时间×0.2610230631。系数来自官方演示稿中的最终前三时间与Alpha记录的明确估算；它不是真实最终隐藏测试中位数，不代表排行榜成绩。更快的方案也可能因布局回退而总分变差，时间因子已经到0.7下限的题继续加速不再直接提分。

算法、预算与实现先在已审计内部数据比较。没有训练、量化或更新权重；原公共数据未进入本轮梯度、参数拟合或网络选择。保留全部失败、每次运行和样例实际重合审计。最终独立内部复核通过真实样本ID排除全部旧题，不将“换随机种子”直接当作没有重合。

首批冻结公开验收为 v057/v073 各三轮完整100题，见 `a100/loop_20261203_232459/RESULTS.md`。后续内部继续比较首起点、重启触发、连续迭代与几何预算，最终候选另行冻结，使用 v057、v073、最终候选三方案各三轮完整100题。每轮轮换方案顺序，新进程、同一A100、两线程、固定种子；同卡外来计算进程与源码/权重/输入指纹均检查。共享主机不等于整机独占，三轮不作统计显著性承诺。初始化不计官方solve，另行新进程审计。

## 文件介绍

| 文件 | 用途 |
|---|---|
| GOAL.md | 固定质量参照、5%限额、优化循环和停止条件 |
| METHOD.md | 官方输入到矩形输出、网络与几何、加速原理和评分公式 |
| SELECTION.json | 首批v073公开验收前的冻结选择，永久保留 |
| FINAL_SELECTION.json | 最终公开验收前的配置、内部证据和选择规则 |
| INTERNAL_RESULTS.md | 全部内部阶段的成本、耗时、去重、失败与停止依据 |
| INTERNAL_PROGRESS.json | 所有内部候选循环、微测试与失败摘要 |
| INTERNAL_OVERLAP_AUDIT.json | 早期36例复核中1例重合、35例真正新题的复算 |
| SETUP_FAILURES.json | 首次驱动路径错误，发生在任何公开求解之前 |
| internal.py | 受审计内部数据的完整求解、轮换及代理评分 |
| internal_fresh.py | 用真实样本ID排除旧题，再作内部复核 |
| bench_network.py | 四种合成规模上的FP32执行图与CUDA Graph微测试 |
| export_internal.py | 删除坐标后导出全部内部指标、耗时、诊断和原文件哈希 |
| run_official.py | 首批v057/v073三轮固定协议、指纹和GPU监控 |
| summarize.py | 首批600题坐标与原公式的独立复核 |
| run_final.py | 最终三方案三轮900题的冻结驱动和资源监控 |
| summarize_final.py | 全900题复核、五情景、固定参照与上一最佳的比较 |
| init_audit.py | 三方案三轮新进程初始化与进程总时间；不读取数据、不求解 |
| internal_evidence/*.json | 对应每次具名内部原记录的无坐标导出，文件名与runs一致 |
| runs/*.json | 服务器保留的内部完整布局与网络微测试，Git忽略 |
| a100/<批次>/config.json | 启动命令、环境、轮换顺序、源码/权重/200数据文件指纹 |
| a100/<批次>/summary.json | 全部6或9次正式运行及原产物指纹 |
| a100/<批次>/comparison.json | 三轮均值、范围、标准差、逐例回退及采用条件 |
| a100/<批次>/SOURCE_AUDIT.json | 已发布源码与实测SHA、历史换行及服务器旧元数据范围 |
| a100/<批次>/ADOPTION.json | 保留v073、拒绝v093的质量及总体成本采用判定 |
| a100/<批次>/FORMULA_TERMS.json | 全部公式因子、时间下限计数和逐轮软违反 |
| a100/<批次>/per_case.csv | 每次求解的原始指标、时间和五种公式重算 |
| a100/<批次>/monitor.json | 同卡进程、GPU状态、主机负载及采样错误 |
| a100/<批次>/initialization.json | 新进程初始化三轮，和solve分开报告 |
| a100/<批次>/RESULTS.md | 完整结果、公式项、实现、局限和复现 |
| baseline_v057/a100/<批次>/round_*/evaluation_config.json | 每轮v057原官方调用命令 |
| optimized_v073/a100/<首批>/round_*/evaluation_config.json | 首批v073原官方调用命令 |
| reference_v073/a100/<最终批次>/round_*/evaluation_config.json | 最终批次中v073同机重测命令 |
| final_candidate/a100/<最终批次>/round_*/evaluation_config.json | 冻结最终候选每轮命令 |
| 各轮/run/summary.json、diagnostics.json | 官方逐例本地Cost、硬软违反、时间和环境 |
| 各轮/scores/score_breakdown.json、per_case.csv | R=1及Alpha历史公式的各项指标 |
| 各轮/estimated_final/scenarios.json、per_case.csv | 五种时间分母的逐例估分 |
| 各轮/run/solutions.json、result.json、rescore.json、run.log | 服务器完整坐标、原输出、日志和重评分；Git忽略 |

## 复现

需要原官方公开输入、共享v020检查点及A100固定环境；内部循环还需要原审计数据清单，不能用公开集代替。所有命令从仓库根目录执行，环境变量见 `project/GUIDE.md`。正式驱动的 `--batch` 必须是一个新名称，不能覆盖已测批次。

```bash
python -B project/model_test/loop_opt/run_final.py --batch <新的批次名>
python -B project/model_test/loop_opt/summarize_final.py --batch <相同批次名>
python -B project/model_test/loop_opt/init_audit.py --output project/model_test/loop_opt/a100/<相同批次名>/initialization.json
```

驱动通过 `project/scripts/test_optimizer.py` 调原官方代码。独立复核需要服务器保存的原坐标；仅克隆摘要不能重新证明坐标合法性。Git保留足够的逐题指标、哈希与全部轮次供核对，完整原产物继续保存在服务器。

### 内部证据逐文件

- `internal_evidence/confidence_cycle.json`：confidence_cycle阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/confidence_endpoints.json`：confidence_endpoints阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/final_internal.json`：final_internal阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/fresh_confirmation.json`：fresh_confirmation阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/geometry_cycle.json`：geometry_cycle阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/holdout_1.json`：holdout_1阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/holdout_2.json`：holdout_2阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/iteration_cycle.json`：iteration_cycle阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/network.json`：network阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/network_graph.json`：network_graph阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/network_typed.json`：network_typed阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/network_unfrozen.json`：network_unfrozen阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/network_unfrozen_warm.json`：network_unfrozen_warm阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/release_confirmation.json`：release_confirmation阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/screen_1.json`：screen_1阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/screen_2.json`：screen_2阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/screen_3.json`：screen_3阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/seed_cycle.json`：seed_cycle阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。
- `internal_evidence/terminal_cycle.json`：terminal_cycle阶段全部结果、样本组、诊断与原文件哈希；布局坐标已删除。

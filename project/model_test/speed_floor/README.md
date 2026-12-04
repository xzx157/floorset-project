# A100 完整求解的时间优化

本目录以 v124 为速度与综合 Cost 对照、v057 为固定布局质量参照，研究原始规模完整流程的进一步加速。内部验证选定并冻结 v156 后，使用同一张 A100 进行三轮完整官方公开 100 题轮换验收。实际已采用入口以第一阶段 `SELECTED.json` 为准。


当前已采用 **v156_cached_position**。三轮完整100题solve **21.335、21.072、21.172秒，均值21.193秒**，比同批v124快36.24%；布局Cost相对固定v57增加4.09%，主时间情景Cost从0.769477降至0.761643。900次全部通过独立核验。已有本机原生缓存时新进程构造均值5.041秒，首次编译另列。[全部正式结果](a100/speed_floor_20261204_165800/RESULTS.md)。

布局 R=1 加权均值相对固定 v057 最多增加 5%；完整 solve 必须更快，主时间情景综合 Cost 必须低于同批 v124。始终要求硬合法、非负、原始规模和原坐标重评分一致。首次编译、后续初始化与 solve 分开记录；不会用算子微测或最快单次替代完整测量。

[算法与约束实现](METHOD.md) · [公开前冻结选择](SELECTION.json) · [新内部样本的事前规则](INTERNAL_SELECTION_PLAN.json)

## 环境与复现

基础 A100 环境、原始数据与共享 v020 权重见 `project/GUIDE.md`。Clarabel0.11.1 使用独立目录，不覆盖原0.9基线；安装和后端检查沿用 `project/model_test/target35/README.md`。直接 L-BFGS-B 驱动在 SciPy1.11.4 上核验；其他不能识别的私有接口使用公开 SciPy 驱动回退。

从仓库根目录运行，选择一张 GPU 并将 CPU 计算线程设为2。`$PYTHON` 为项目 Python，`$COURSE_DIR` 为本项目服务器目录。对新机器生成自己的后端记录，不沿用历史服务器绝对路径：

```bash
export FLOORSET_DEVICE=cuda:0
export FLOORSET_CLARABEL011_PATH="$COURSE_DIR/environments/clarabel-011/clarabel"
export NUMBA_CACHE_DIR="$COURSE_DIR/cache/numba"
"$PYTHON" -B project/model_test/target35/check_backend.py --output project/model_test/speed_floor/<新后端记录>.json
"$PYTHON" -B project/model_test/speed_floor/check_driver.py --output project/model_test/speed_floor/<新ABI记录>.json
"$PYTHON" -B project/model_test/speed_floor/run_a100.py --backend-env project/model_test/speed_floor/<新后端记录>.json --batch <新批次>
"$PYTHON" -B project/model_test/speed_floor/summarize.py --batch <相同批次>
"$PYTHON" -B project/model_test/speed_floor/init_audit.py --output project/model_test/speed_floor/a100/<相同批次>/initialization.json
```

`CUDA_VISIBLE_DEVICES` 应设置为一张 A100 的编号或 UUID。原始坐标、完整结果与日志保留在服务器，Git 只分发代码、指标、证据与复现说明。不得覆盖历史批次。

v156 的本机原生核缓存会在首次构造时生成，不包含任何题目布局。缓存缺失时照常编译；后续进程可直接载入。单独检查首次与后续启动：

```bash
"$PYTHON" -B project/model_test/speed_floor/cache_audit.py --version v156_cached_position --output project/model_test/speed_floor/<新缓存审计>.json
```

该命令不读数据、不求布局；如果缓存已经存在，第一轮也不代表首次安装耗时。原始缓存审计保留每轮命中/未命中、构造时间与进程时间。原生缓存不作为跨机器发布的模型附件。

## 文件介绍

| 文件 | 职责 |
|---|---|
| README.md | 目标、环境、复现及逐文件导航 |
| METHOD.md | 官方输入输出、完整算法、精度实验及验收条件 |
| SELECTION.json | 公开前冻结的唯一候选、样本审计、内部证据 SHA 与事前规则 |
| INTERNAL_SELECTION_PLAN.json | 新内部样本的历史排除清单、种子与优先选择更快方案的规则 |
| SETUP_FAILURES.json | 初始分析脚本和未完成内部批次的失败与退出记录 |
| DRIVER_PARITY.json | 有界二次函数上的驱动逐位一致性、迭代数及源码 SHA |
| CACHE_AUDIT.json | 首次创建缓存与后续新进程构造的原记录和命中次数 |
| INTERNAL_SUMMARY.json | 所有内部阶段、退出状态、原记录 SHA、逐批摘要 |
| INTERNAL_RESULTS.md | 内部完整对比、筛选理由、失败及取舍 |
| profile_internal.py | 重放内部开发样例的完整 cProfile 热点；分析器耗时不作正式成绩 |
| internal.py | 新样本排除/抽样或明确同题重放，轮换完整求解并每题落盘 |
| job.py | 单 GPU 任务锁、进程退出码与周期资源记录 |
| check_driver.py | 合成有界二次函数，对照公开 SciPy 和新驱动 |
| cache_audit.py | 三个新进程的构造、缓存命中/未命中、进程时间；不读布局数据 |
| export_internal.py | 导出所有已完成/失败内部证据并去掉布局坐标 |
| run_a100.py | 三方案三轮完整公开100题、冻结所有源码/数据/权重/外部后端并监控GPU |
| summarize.py | 独立复核全部900题、原公式、五种时间情景及采用条件 |
| init_audit.py | 三方案各三次独立新进程初始化与显存，不调用 solve |
| internal_evidence/<阶段>.json | 逐题时间、质量、诊断、组ID与原SHA，已删除坐标 |
| internal_evidence/<阶段>.exit.json | 任务命令、退出码、完整墙钟；不是官方 solve 成绩 |
| runs/<阶段>.json | 服务器完整内部记录与布局，Git 忽略 |
| runs/<阶段>.partial.json | 每题恢复检查点；有完整结果时不重复分发 |
| runs/<阶段>.log、*.resources.jsonl | 服务器日志与资源采样，Git 忽略 |
| a100/<批次>/config.json | 测试前固定的环境、顺序、命令及源码/数据/权重/后端指纹 |
| a100/<批次>/summary.json | 所有九次完整运行及每份原产物 SHA |
| a100/<批次>/comparison.json | 900题独立核算、三轮统计、逐题变化与采用判定 |
| a100/<批次>/per_case.csv | 全900次质量、完整solve和五种时间情景逐题结果 |
| a100/<批次>/monitor.json | 所选GPU进程、设备状态、外来进程与主机负载采样 |
| a100/<批次>/initialization.json | 全部九次独立初始化与进程耗时 |
| a100/<批次>/SOURCE_AUDIT.json | 发布 Git 对象与实测源码指纹的对应关系 |
| a100/<批次>/FORMULA_TERMS.json | 官方公式因子、软违反、时间下限与敏感性 |
| a100/<批次>/ADOPTION.json | 实际采用版本、固定参照及各验收条件 |
| a100/<批次>/RESULTS.md | 完整结果、实现、公式、限制和复现 |
| baseline_v057/a100/<批次>/round_*/evaluation_config.json | v57每轮原始官方命令 |
| reference_v124/a100/<批次>/round_*/evaluation_config.json | v124每轮原始官方命令 |
| candidate_v156/a100/<批次>/round_*/evaluation_config.json | v156每轮原始官方命令 |
| 各轮/run/summary.json、diagnostics.json | 逐题成本、完整solve、硬软违反与重评分状态 |
| 各轮/scores/score_breakdown.json、per_case.csv | R=1及历史Alpha口径的官方公式各项 |
| 各轮/estimated_final/scenarios.json、per_case.csv | 五种时间分母的逐题重算与加权结果 |
| 各轮/run/solutions.json、result.json、rescore.json、run.log | 服务器完整坐标、原结果和日志，Git 忽略 |


## 内部证据逐文件

- `internal_evidence/cache_audit.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/combined_screen.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/combined_screen.json`：该具名阶段的逐题指标、诊断、原SHA或分析记录，已去布局坐标。
- `internal_evidence/early_exit_screen.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/early_exit_screen.json`：该具名阶段的逐题指标、诊断、原SHA或分析记录，已去布局坐标。
- `internal_evidence/exact_gate_screen.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/exact_gate_screen.json`：该具名阶段的逐题指标、诊断、原SHA或分析记录，已去布局坐标。
- `internal_evidence/exact_saturation_screen.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/exact_saturation_screen.json`：该具名阶段的逐题指标、诊断、原SHA或分析记录，已去布局坐标。
- `internal_evidence/expanded120.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/expanded120.json`：该具名阶段的逐题指标、诊断、原SHA或分析记录，已去布局坐标。
- `internal_evidence/feasibility_screen.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/feasibility_screen.json`：该具名阶段的逐题指标、诊断、原SHA或分析记录，已去布局坐标。
- `internal_evidence/formal_init.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/fp16_screen.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/fp16_screen.json`：该具名阶段的逐题指标、诊断、原SHA或分析记录，已去布局坐标。
- `internal_evidence/fresh72.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/fresh72.json`：该具名阶段的逐题指标、诊断、原SHA或分析记录，已去布局坐标。
- `internal_evidence/lbfgs_memory_screen.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/lbfgs_memory_screen.json`：该具名阶段的逐题指标、诊断、原SHA或分析记录，已去布局坐标。
- `internal_evidence/operator_fp32.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/operator_fp32.json`：该具名阶段的逐题指标、诊断、原SHA或分析记录，已去布局坐标。
- `internal_evidence/precision_screen.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/profile_v124.json`：该具名阶段的逐题指标、诊断、原SHA或分析记录，已去布局坐标。
- `internal_evidence/restart_screen.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/restart_screen.json`：该具名阶段的逐题指标、诊断、原SHA或分析记录，已去布局坐标。
- `internal_evidence/sequential_screen.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/sequential_screen.json`：该具名阶段的逐题指标、诊断、原SHA或分析记录，已去布局坐标。
- `internal_evidence/single_quality_screen.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/single_quality_screen.json`：该具名阶段的逐题指标、诊断、原SHA或分析记录，已去布局坐标。
- `internal_evidence/speed_floor_20261204_165800.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/tf32_isolated.exit.json`：任务命令、退出码及墙钟。
- `internal_evidence/tf32_isolated.json`：该具名阶段的逐题指标、诊断、原SHA或分析记录，已去布局坐标。

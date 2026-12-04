# 内部实现比较与选型

有效配对阶段记录 2112 次完整内部求解，涉及 228 个不同样本组。另有12题 cProfile 分析，不计入正式速度成绩。开发筛选36题取自既有内部72题；扩大120题重放使用既有 qp120_replay；最后新72题按组ID排除全部465个历史样本。不同阶段的时间不可当作同机同时对照直接混比；每表首行为本批参照。

选型规则在 INTERNAL_SELECTION_PLAN.json 预先固定：相对同批 v057 布局 Cost 均值增幅不超过5%，整体时间代理 Cost 低于 v124，且全部硬合法、非负后，优先选择更快的方案。它不是最低布局 Cost 或最低综合 Cost 的无条件选择。内部时间代理是按模块数量匹配 Alpha 时间的估算，不是公开或隐藏成绩。

## 完整有效阶段

### combined_screen

样例 36；同题重放来源 `project/model_test/target35/runs/independent72.json`；原记录 SHA `3fdf309357953f6babaf7e56d3515fe3670e3e22eb41b1da216e1c6976fbd7f0`。

| 版本 | 完整solve秒 | 布局Cost | 含时代理Cost | 相对本批首项布局 |
|---|---:|---:|---:|---:|
| v148_single17_gate06 | 7.715438 | 1.163012559 | 0.816547447 | 1.000000 |
| v149_single17_gate06_tf32 | 8.258938 | 1.169989872 | 0.821333521 | 1.005999 |
| v150_single17_position | 7.375143 | 1.169098734 | 0.820686739 | 1.005233 |

### early_exit_screen

样例 36；同题重放来源 `project/model_test/target35/runs/independent72.json`；原记录 SHA `64a65f8a514f1288187aa16577a9136ffd3557b803837b5519b478d9262ec8d0`。

| 版本 | 完整solve秒 | 布局Cost | 含时代理Cost | 相对本批首项布局 |
|---|---:|---:|---:|---:|
| v126_direct_lbfgsb | 10.750856 | 1.154642102 | 0.815634877 | 1.000000 |
| v132_proxy_exit0 | 11.303362 | 1.154641532 | 0.816162838 | 1.000000 |
| v134_proxy_exit02 | 10.571624 | 1.154600103 | 0.814290855 | 0.999964 |

### exact_gate_screen

样例 36；同题重放来源 `project/model_test/target35/runs/independent72.json`；原记录 SHA `50bcc01bc1c7453837b6e4516dc140348d24c3ba0a2be3509b637bd8c5238903`。

| 版本 | 完整solve秒 | 布局Cost | 含时代理Cost | 相对本批首项布局 |
|---|---:|---:|---:|---:|
| v126_direct_lbfgsb | 10.133141 | 1.154635644 | 0.814228434 | 1.000000 |
| v145_exact_gate06 | 8.975686 | 1.169031383 | 0.822433839 | 1.012468 |
| v147_position_only | 8.479181 | 1.174688845 | 0.827272810 | 1.017368 |

### exact_saturation_screen

样例 36；同题重放来源 `project/model_test/target35/runs/independent72.json`；原记录 SHA `3d0259bf1e02fa400840302a4bc2839150e24ff514a95de50200ffa43b8e3936`。

| 版本 | 完整solve秒 | 布局Cost | 含时代理Cost | 相对本批首项布局 |
|---|---:|---:|---:|---:|
| v126_direct_lbfgsb | 9.934133 | 1.154669973 | 0.815089216 | 1.000000 |
| v135_exact_saturation0 | 10.309637 | 1.154665657 | 0.813959548 | 0.999996 |
| v137_exact_saturation03 | 10.172137 | 1.154671184 | 0.815131094 | 1.000001 |

### expanded120

样例 120；同题重放来源 `project/model_test/target35/runs/qp120_replay.json`；原记录 SHA `2d52e3a69367fed49758f5a4127a629cafdf02380ee4e0f6e57c05238b873895`。

| 版本 | 完整solve秒 | 布局Cost | 含时代理Cost | 相对本批首项布局 |
|---|---:|---:|---:|---:|
| v057_preserved_refinement | 91.773151 | 1.174024031 | 0.997723014 | 1.000000 |
| v124_projection_full_qp | 43.998443 | 1.193556372 | 0.904131828 | 1.016637 |
| v142_single_quality17 | 36.958344 | 1.184374624 | 0.876809244 | 1.008816 |
| v148_single17_gate06 | 31.604109 | 1.204709597 | 0.881016740 | 1.026137 |
| v150_single17_position | 30.857275 | 1.210639933 | 0.883241013 | 1.031188 |

### feasibility_screen

样例 36；同题重放来源 `project/model_test/target35/runs/independent72.json`；原记录 SHA `9b930e5632b183a07481ddd2b582c29b17e373cd952b420bd9bbdd71789b3684`。

| 版本 | 完整solve秒 | 布局Cost | 含时代理Cost | 相对本批首项布局 |
|---|---:|---:|---:|---:|
| v126_direct_lbfgsb | 10.886105 | 1.154679622 | 0.814079522 | 1.000000 |
| v131_feasibility_restarts | 8.389826 | 1.173490089 | 0.821482731 | 1.016291 |

### fp16_screen

样例 36；同题重放来源 `project/model_test/target35/runs/independent72.json`；原记录 SHA `5e2a5995fc0775b78c571ccc90fd27495576469280ea429d9161befc1a531c29`。

| 版本 | 完整solve秒 | 布局Cost | 含时代理Cost | 相对本批首项布局 |
|---|---:|---:|---:|---:|
| v126_direct_lbfgsb | 10.154402 | 1.154623223 | 0.813849215 | 1.000000 |
| v139_fp16_forward | 11.188679 | 1.154844295 | 0.815472919 | 1.000191 |

### fresh72

样例 72；同题重放来源 `None`；原记录 SHA `14b98c0b95267d64838e120d758f47feb1c7c4db3c83e5b5fe1a469926d6216e`。

| 版本 | 完整solve秒 | 布局Cost | 含时代理Cost | 相对本批首项布局 |
|---|---:|---:|---:|---:|
| v057_preserved_refinement | 55.160933 | 1.189584612 | 1.022795350 | 1.000000 |
| v124_projection_full_qp | 26.701499 | 1.214346077 | 0.917983246 | 1.020815 |
| v154_cached_kernels | 22.475973 | 1.215131841 | 0.895301180 | 1.021476 |
| v155_cached_gate06 | 19.067643 | 1.232784500 | 0.893993065 | 1.036315 |
| v156_cached_position | 18.341062 | 1.241289718 | 0.898271337 | 1.043465 |

### lbfgs_memory_screen

样例 36；同题重放来源 `project/model_test/target35/runs/independent72.json`；原记录 SHA `b4db8c903e300e52f9ae9187481c038db932ffe35365e40d38efb59157b2ed41`。

| 版本 | 完整solve秒 | 布局Cost | 含时代理Cost | 相对本批首项布局 |
|---|---:|---:|---:|---:|
| v142_single_quality17 | 8.850726 | 1.148402704 | 0.806763485 | 1.000000 |
| v151_lbfgs_memory10 | 8.936029 | 1.158135185 | 0.813264353 | 1.008475 |
| v152_lbfgs_memory5 | 8.276773 | 1.155832194 | 0.811130461 | 1.006469 |

### operator_fp32

样例 36；同题重放来源 `project/model_test/target35/runs/independent72.json`；原记录 SHA `96967b758f13a361a953816ea37c37434d313cbab6a1d8ca6eb46065c9fd71c8`。

| 版本 | 完整solve秒 | 布局Cost | 含时代理Cost | 相对本批首项布局 |
|---|---:|---:|---:|---:|
| v057_preserved_refinement | 24.463767 | 1.135285109 | 0.884599390 | 1.000000 |
| v124_projection_full_qp | 11.451920 | 1.154671309 | 0.816770570 | 1.017076 |
| v126_direct_lbfgsb | 11.108620 | 1.154676527 | 0.816411920 | 1.017081 |

### restart_screen

样例 36；同题重放来源 `project/model_test/target35/runs/independent72.json`；原记录 SHA `6d627838fc51ba0bbfdbbaafe2c9333ec848ec746747474a2419ee0d7ae677a7`。

| 版本 | 完整solve秒 | 布局Cost | 含时代理Cost | 相对本批首项布局 |
|---|---:|---:|---:|---:|
| v126_direct_lbfgsb | 9.976882 | 1.154628703 | 0.813332613 | 1.000000 |
| v129_restart125 | 10.247381 | 1.154630500 | 0.814861323 | 1.000002 |
| v130_restart150 | 9.384087 | 1.154672692 | 0.814218769 | 1.000038 |

### sequential_screen

样例 36；同题重放来源 `project/model_test/target35/runs/independent72.json`；原记录 SHA `164d11b896e618dea2e3e44a7f5d22c5410885bec615a7ff5c205615d8af4c50`。

| 版本 | 完整solve秒 | 布局Cost | 含时代理Cost | 相对本批首项布局 |
|---|---:|---:|---:|---:|
| v126_direct_lbfgsb | 10.573894 | 1.154634950 | 0.813045116 | 1.000000 |
| v140_sequential_recovery | 10.902363 | 1.154663748 | 0.815720092 | 1.000025 |

### single_quality_screen

样例 36；同题重放来源 `project/model_test/target35/runs/independent72.json`；原记录 SHA `9a741efdb5daa4872c7a630d530ae2515886103263854bb244127dd59e0f6f62`。

| 版本 | 完整solve秒 | 布局Cost | 含时代理Cost | 相对本批首项布局 |
|---|---:|---:|---:|---:|
| v126_direct_lbfgsb | 10.039513 | 1.154635484 | 0.814631150 | 1.000000 |
| v142_single_quality17 | 9.329176 | 1.148409824 | 0.806778827 | 0.994608 |
| v143_single_quality41 | 8.744935 | 1.184157509 | 0.832312571 | 1.025568 |

### tf32_isolated

样例 36；同题重放来源 `project/model_test/target35/runs/independent72.json`；原记录 SHA `a894330514a4d821b00dbd1bc05b02ee2c25e4b09afaaff6e9204620dc857f3a`。

| 版本 | 完整solve秒 | 布局Cost | 含时代理Cost | 相对本批首项布局 |
|---|---:|---:|---:|---:|
| v126_direct_lbfgsb | 11.174881 | 1.154635630 | 0.815702436 | 1.000000 |
| v127_scoped_tf32 | 10.926740 | 1.155802655 | 0.815622274 | 1.001011 |

## 取舍与停止依据

直接驱动与空工作清理取得小幅实现收益。TF32单独完成但收益很小；直接FP16并未更快；混合TF32/BF16批次退出139，无完整配对结果，不能认定崩溃的具体原因。串行双起点没有改善；放宽重启阈值和完全取消质量重启虽有时间收益，综合代理Cost回退。

只保留质量起点17在扩大120题上同时改善时间与质量；仅保留41则较差。无硬合法候选时始终保留17/41两起点，不把硬合法恢复削掉。更激进的精确形状求解缩减显著省时，但布局Cost回退；在全新72题上仍满足固定质量及相对v124整体Cost条件。减少L-BFGS-B历史向量未改善整体Cost，因此不采用。

新72题中，v154完整精修、v155按代理门限精修、v156只保留位置QP的质量增幅分别为2.148%、3.632%、4.346%；三者整体代理Cost均低于v124。按事前优先速度的规则冻结v156，完整solve从26.701499降至18.341062秒，减少31.311%；代理Cost从0.917983降至0.898271。若以更低Cost而非更低耗时为首要目标，内部数据上的v155更有吸引力；它不是本轮公开验收候选。

原生缓存不改变数值算法。无数据初始化审计第一次21.751731秒、11次缓存未命中；后两次全新进程5.431079和5.174387秒，各11次命中。首次编译记录保留，不能把后续初始化称作首次安装耗时。

算法比较已覆盖调用链、GPU精度、重启阈值、起点数量/顺序/调度、几何退出条件、精修预算与L-BFGS-B历史向量。除硬合法外，质量/时间均受数值轨迹、墙钟预算和样本分布影响；本轮选型不证明达到全局最优。冻结后只进行完整公开验收，不依据公开逐题结果继续调预算或权重。

## 文件介绍

- INTERNAL_RESULTS.md：本表、选择规则及限制。
- INTERNAL_SUMMARY.json：全部具名阶段、原SHA和退出记录。
- INTERNAL_SELECTION_PLAN.json：新样本排除清单与选型规则。
- SELECTION.json：公开前冻结的v156、全部有效内部证据SHA与交集为0的组审计。
- SETUP_FAILURES.json：分析脚本名冲突、初次未记录退出状态和退出139的未完成批次。
- DRIVER_PARITY.json：有界二次函数上的逐位一致性。
- CACHE_AUDIT.json：首次缓存创建与后续新进程启动的全部记录。
- internal_evidence/*.json：下列逐文件记录，删除坐标；服务器 runs/ 中保留原文件。

- `internal_evidence/cache_audit.exit.json`：后台任务退出码、命令与墙钟，不是solve速度成绩。
- `internal_evidence/combined_screen.exit.json`：后台任务退出码、命令与墙钟，不是solve速度成绩。
- `internal_evidence/combined_screen.json`：具名阶段的全部逐题指标、诊断、原文件SHA或分析数据。
- `internal_evidence/early_exit_screen.exit.json`：后台任务退出码、命令与墙钟，不是solve速度成绩。
- `internal_evidence/early_exit_screen.json`：具名阶段的全部逐题指标、诊断、原文件SHA或分析数据。
- `internal_evidence/exact_gate_screen.exit.json`：后台任务退出码、命令与墙钟，不是solve速度成绩。
- `internal_evidence/exact_gate_screen.json`：具名阶段的全部逐题指标、诊断、原文件SHA或分析数据。
- `internal_evidence/exact_saturation_screen.exit.json`：后台任务退出码、命令与墙钟，不是solve速度成绩。
- `internal_evidence/exact_saturation_screen.json`：具名阶段的全部逐题指标、诊断、原文件SHA或分析数据。
- `internal_evidence/expanded120.exit.json`：后台任务退出码、命令与墙钟，不是solve速度成绩。
- `internal_evidence/expanded120.json`：具名阶段的全部逐题指标、诊断、原文件SHA或分析数据。
- `internal_evidence/feasibility_screen.exit.json`：后台任务退出码、命令与墙钟，不是solve速度成绩。
- `internal_evidence/feasibility_screen.json`：具名阶段的全部逐题指标、诊断、原文件SHA或分析数据。
- `internal_evidence/fp16_screen.exit.json`：后台任务退出码、命令与墙钟，不是solve速度成绩。
- `internal_evidence/fp16_screen.json`：具名阶段的全部逐题指标、诊断、原文件SHA或分析数据。
- `internal_evidence/fresh72.exit.json`：后台任务退出码、命令与墙钟，不是solve速度成绩。
- `internal_evidence/fresh72.json`：具名阶段的全部逐题指标、诊断、原文件SHA或分析数据。
- `internal_evidence/lbfgs_memory_screen.exit.json`：后台任务退出码、命令与墙钟，不是solve速度成绩。
- `internal_evidence/lbfgs_memory_screen.json`：具名阶段的全部逐题指标、诊断、原文件SHA或分析数据。
- `internal_evidence/operator_fp32.exit.json`：后台任务退出码、命令与墙钟，不是solve速度成绩。
- `internal_evidence/operator_fp32.json`：具名阶段的全部逐题指标、诊断、原文件SHA或分析数据。
- `internal_evidence/precision_screen.exit.json`：后台任务退出码、命令与墙钟，不是solve速度成绩。
- `internal_evidence/profile_v124.json`：具名阶段的全部逐题指标、诊断、原文件SHA或分析数据。
- `internal_evidence/restart_screen.exit.json`：后台任务退出码、命令与墙钟，不是solve速度成绩。
- `internal_evidence/restart_screen.json`：具名阶段的全部逐题指标、诊断、原文件SHA或分析数据。
- `internal_evidence/sequential_screen.exit.json`：后台任务退出码、命令与墙钟，不是solve速度成绩。
- `internal_evidence/sequential_screen.json`：具名阶段的全部逐题指标、诊断、原文件SHA或分析数据。
- `internal_evidence/single_quality_screen.exit.json`：后台任务退出码、命令与墙钟，不是solve速度成绩。
- `internal_evidence/single_quality_screen.json`：具名阶段的全部逐题指标、诊断、原文件SHA或分析数据。
- `internal_evidence/tf32_isolated.exit.json`：后台任务退出码、命令与墙钟，不是solve速度成绩。
- `internal_evidence/tf32_isolated.json`：具名阶段的全部逐题指标、诊断、原文件SHA或分析数据。

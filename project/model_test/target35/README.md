# A100完整100题的35秒目标

目标是同一单张A100上、完整官方公开100题的solve合计均值不超过35秒；固定质量参照v057，官方R=1加权布局Cost增幅不超过5%，主时间情景总体Cost低于同批v073和v057。原始规模、硬合法、非负和原官方坐标重评分一致均不可放宽。初始化单列，不计入官方solve。

当前采用v124：三轮均值33.174990秒，最高33.280063秒；布局Cost相对固定v57增加1.224%，主情景估分较v73降低6.213%。实际采用状态由第一阶段SELECTED.json和批次ADOPTION.json指明。[完整结果](a100/target35_20261204_133323/RESULTS.md)。算法与预算仅在受审计内部数据开发；本轮未训练、量化或更新v020权重。公开集在冻结后只作完整验收。

## 实现

保留原80/120/140三段连续优化、原0/17/41起点和1.15触发条件。初始锥投影从两次变为一次，锥、分离关系与最终实际硬检查保留。Clarabel0.11.1 QDLDL在独立安装目录按实例加载，原0.9基线环境不覆盖。v124保留v073完整位置QP预算0.004+0.0005N秒和一次精确HPWL/形状锥，取消额外形状邻域；原滑动、接触修复和有限ECBL保持。

该变化影响求解轨迹，不保证布局逐位相同。内部筛选排除了过短连续迭代、faer调度、过紧QP预算以及超过5%质量限额的方案。完整内部记录与失败保留，不能只展示最快一次。

内部新样本先按实际组ID排除所有已用样本，再从剩余池均匀抽样；只换随机种子不足以证明独立性。初版抽样器候选池不足时在0题前停止，随后换用上述流程；原helper保持原样。

## 正式协议

v057、v073、v124在同一A100、同一全局环境、两线程设置和固定种子下，各三个新进程，每次完整100题；顺序完整轮换。全部900次原始输出保留。新旧Clarabel二进制与接口、推理源码、配置、权重和200个原始数据文件在测量前后核验SHA。选定GPU采样检查外来计算进程，共享主机其他资源不保证独占。

主时间情景沿用Alpha逐例中位时间×0.26102306306451606，并另列0.20/0.35/0.50/1.00倍敏感性。该情景是估算，不是真实最终中位数或排行榜成绩。每个样例按原公式计算后再做exp(N/12)加权，不能用总时间比替代逐例得分。

## 环境与复现

从仓库根目录运行，基础A100环境和共享v020权重见project/GUIDE.md。保持原Clarabel0.9环境，另装新后端：

```bash
"$PYTHON" -m pip install --no-deps --target "$COURSE_DIR/environments/clarabel-011" -r project/model_test/target35/environment-clarabel011.txt
export FLOORSET_CLARABEL011_PATH="$COURSE_DIR/environments/clarabel-011/clarabel"
"$PYTHON" -B project/model_test/target35/check_backend.py --output project/model_test/target35/<新环境记录>.json
"$PYTHON" -B project/model_test/target35/run_a100.py --backend-env project/model_test/target35/<新环境记录>.json --batch <新批次>
"$PYTHON" -B project/model_test/target35/summarize.py --batch <相同批次>
"$PYTHON" -B project/model_test/target35/init_audit.py --output project/model_test/target35/a100/<相同批次>/initialization.json
```

不得覆盖既有批次。原坐标重评分的独立核验需要服务器保留的solutions.json；Git只分发代码、去坐标内部证据和正式小型指标。新机器应生成自己的后端记录，历史记录的服务器绝对路径保持原样。

后端选择依据：[Clarabel官方线性求解器说明](https://clarabel.org/stable/user_guide_linsolvers/)。实际速度由完整solve验收，算子微测试不替代整流程计时。

## 文件介绍

| 文件 | 职责 |
|---|---|
| METHOD.md | 官方输入到输出、实际后端、预算、质量限制及后续代码位置 |
| README.md | 目标、方法、环境、协议与逐文件导航 |
| SELECTION.json | 公开前固定的候选、质量/时间条件和内部证据哈希 |
| SETUP_FAILURES.json | 首个完整配对样例前终止的类兼容与抽样停止记录 |
| BACKEND_ENV.json | 早期后端微测试、原0.9与私有0.11文件哈希 |
| BACKEND_ENV_VALIDATED.json | 正式使用的版本、真实线性后端和类/锥类型检查及二进制SHA |
| environment-clarabel011.txt | 独立后端的固定版本依赖 |
| check_backend.py | 合成QP、关键字默认值、私有锥类型、版本和文件SHA检查；不读布局数据 |
| profile_internal.py | 12道受审计新内部题的完整solve热点；含cProfile开销，不作正式成绩 |
| internal.py | 排除旧组后均匀采样，轮换完整求解、硬检查和每题落盘 |
| export_internal.py | 保留所有阶段/失败的指标与哈希，删除布局坐标后导出 |
| run_a100.py | 冻结三方案三轮完整公开100题、依赖、源码/数据/权重/二进制与资源监控 |
| summarize.py | 全900题独立公式/原坐标证据复核、三轮统计和35秒/5%验收 |
| init_audit.py | 三方案各三次新进程构造、进程总时间与显存；不读数据、不调用solve |
| INTERNAL_SUMMARY.json | 全部内部阶段、组数、原记录SHA和进程退出汇总 |
| INTERNAL_RESULTS.md | 内部方法比较、实际去重、失败与选型解释 |
| internal_evidence/<阶段>.json | 具名原内部阶段的逐题时间、质量、诊断和原文件SHA，删除坐标 |
| runs/<阶段>.json | 服务器完整内部布局与记录，Git忽略 |
| runs/<阶段>.partial.json | 服务器逐题恢复检查点，完整阶段另有不可覆盖的最终JSON |
| runs/<阶段>.driver.log、driver.exit.json | 后台运行的日志、退出状态和墙钟；不替代solve计时 |
| a100/<批次>/config.json | 测试前固定环境、顺序、命令与全部指纹 |
| a100/<批次>/summary.json | 全部9次完整运行和各原产物SHA |
| a100/<批次>/comparison.json | 900题复核、均值/范围/标准差、逐题变化和采用判定 |
| a100/<批次>/per_case.csv | 全900次的质量、solve与五种情景逐例核算 |
| a100/<批次>/SOURCE_AUDIT.json | 发布源码字节与实测SHA、服务器旧元数据范围 |
| a100/<批次>/FORMULA_TERMS.json | 公式因子、软违反和时间下限计数 |
| a100/<批次>/ADOPTION.json | 实际推荐版本及35秒、5%、总体Cost条件 |
| a100/<批次>/monitor.json | GPU进程/状态与主机负载采样 |
| a100/<批次>/initialization.json | 全部九次独立新进程初始化原记录 |
| a100/<批次>/RESULTS.md | 完整结果、算法、公式、限制和复现报告 |
| 各方案/a100/<批次>/round_*/evaluation_config.json | 每轮原官方命令 |
| 各轮/run/summary.json、diagnostics.json | 原官方每题质量、硬软违反、完整时间与原坐标重评分状态 |
| 各轮/scores/score_breakdown.json、per_case.csv | R=1和Alpha历史公式项 |
| 各轮/estimated_final/scenarios.json、per_case.csv | 五种时间分母的完整估分 |
| 各轮/run/solutions.json、result.json、rescore.json、run.log | 服务器完整坐标、原结果与日志，Git忽略 |

### 内部证据逐文件

- `internal_evidence/backend_screen.json`：backend_screen具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。
- `internal_evidence/fresh120.driver.exit.json`：fresh120.driver.exit具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。
- `internal_evidence/fresh120_uniform.driver.exit.json`：fresh120_uniform.driver.exit具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。
- `internal_evidence/fresh120_uniform.json`：fresh120_uniform具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。
- `internal_evidence/geometry_screen.driver.exit.json`：geometry_screen.driver.exit具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。
- `internal_evidence/geometry_screen.json`：geometry_screen具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。
- `internal_evidence/independent72.driver.exit.json`：independent72.driver.exit具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。
- `internal_evidence/independent72.json`：independent72具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。
- `internal_evidence/iteration_screen.json`：iteration_screen具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。
- `internal_evidence/profile.json`：profile具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。
- `internal_evidence/projection_screen.json`：projection_screen具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。
- `internal_evidence/qp120_replay.driver.exit.json`：qp120_replay.driver.exit具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。
- `internal_evidence/qp120_replay.json`：qp120_replay具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。
- `internal_evidence/residual_screen.driver.exit.json`：residual_screen.driver.exit具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。
- `internal_evidence/residual_screen.json`：residual_screen具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。
- `internal_evidence/restart_screen.json`：restart_screen具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。
- `internal_evidence/target35_20261204_133323.driver.exit.json`：target35_20261204_133323.driver.exit具名阶段或退出记录，保留全部指标/诊断及原SHA，删除布局坐标。

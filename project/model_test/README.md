# 测试与证据索引

当前采用 **v156**，单A100三轮完整100题solve均值 **21.193秒**，比同批v124快36.24%；布局Cost相对固定v57增加4.09%≤5%，主时间情景Cost降低1.02%，900次全部原坐标重评分一致。[本轮完整报告](speed_floor/a100/speed_floor_20261204_165800/RESULTS.md) · [方法与复现](speed_floor/README.md)。

## v159 / v160新增同A100测评

2026-12-16，两批各900次完整正式求解，全部通过原坐标核验。v160与v159只用第二批同卡数据直接比较：solve均值16.003对15.908秒，布局Cost1.055323对1.056334，主时间情景Cost0.739213对0.739721。全部轮次和初始化另列，v156较高耗时轮次保留。

文件介绍：

- `v159_v160_a100/README.md`：完整协议、环境和文件级导航。
- `v159_v160_a100/RESULTS.md`：主结论、同批比较与局限。
- `v159_v160_a100/RESULTS.json`：两批所有指标及初始化汇总。
- `v159_v160_a100/PLAN.json`：固定版本、顺序、种子、单卡与原权重SHA。
- `v159_v160_a100/ASSET_PROVENANCE.json`：用户发布的larger12原权重、Git对象与SHA。
- `v159_v160_a100/HARDWARE.json`：CPU/GPU/驱动与线程配置。
- `v159_v160_a100/run_a100.py`：冻结源/数据/权重、运行与GPU监控。
- `v159_v160_a100/summarize.py`：原规模和900例公式/坐标证据独立复核。
- `v159_v160_a100/init_audit.py`：各版三个全新进程构造，计时单列。
- `v159_v160_a100/job.py`：单GPU锁、资源记录及明确退出状态。
- `v159_v160_a100/a100/v159_20261216_141615/RESULTS.md`：v057/v156/v159完整结果。
- `v159_v160_a100/a100/v160_20261216_matched/RESULTS.md`：v156/v159/v160直接比较。
- 各批 `config.json`、`summary.json`、`comparison.json`、`per_case.csv`：冻结配置、完整运行、独立比较与逐题数值。
- 各批 `TIME_FACTORS.json`、`monitor.json`、`initialization.json`、`SOURCE_AUDIT.json`：时间因子、GPU采样、构造原记录与源码对应。

## 当前文件介绍

- `speed_floor/README.md`：本轮目标、环境、复现和完整文件级导航。
- `speed_floor/METHOD.md`：输入输出、硬软约束和加速实现。
- `speed_floor/SELECTION.json`：公开前唯一冻结候选及内部证据。
- `speed_floor/INTERNAL_SELECTION_PLAN.json`：新内部样本排除和事前规则。
- `speed_floor/INTERNAL_RESULTS.md`：2112次有效内部求解、全部失败及取舍。
- `speed_floor/run_a100.py`：三方案完整轮换与冻结/监控。
- `speed_floor/summarize.py`：900题公式与坐标证据独立复核。
- `speed_floor/init_audit.py`：新进程初始化，另列于solve。
- `speed_floor/cache_audit.py`：首次编译与后续缓存命中原记录。
- `speed_floor/check_driver.py`：L-BFGS-B驱动ABI逐位对照。
- `speed_floor/a100/speed_floor_20261204_165800/RESULTS.md`：当前全部结果、公式和敏感性。
- 同批 `config.json`、`summary.json`、`comparison.json`、`per_case.csv`：冻结配置、全部运行、独立汇总及逐题数据。
- 同批 `ADOPTION.json`、`FORMULA_TERMS.json`、`SOURCE_AUDIT.json`：采用条件、公式各项与源码对应。
- 同批 `monitor.json`、`initialization.json`：资源监控和全部初始化原记录。

以下为历史批次，各自保留当时路径、口径和结果，不与当前成绩混算。

# 历史四方案A100统一测评

本次仅比较hina单张A10080GB上的v020最终版与initial placement v048/v049/v050。各方案别名入口分别位于final_v020/、initial_v048/、initial_v049/、initial_v050/，原算法和共同checkpoint不修改。

## 测试口径

预先固定三轮，每轮四个完整官方公开100题，按循环移位顺序独立启动进程。每题保持原模块数量、原约束与原编号；不复用其他方案的布局。固定种子20261011与2线程，只有一张可见A100，全部实际solve计时，原官方初始化排除口径不变。各求解入口返回主机上的矩形数据，CUDA预测在进入后续几何前已同步到主机。

每次保存坐标并由原官方评测器重评分，完成后独立复算1200例公式。报告所有轮次的均值、范围和标准差，不挑最快/最低分轮次。监控选定GPU的外部计算进程与负载；共享节点不能保证整机完全独占，报告保留这一限制。

本地R=1是官方仓库原评分器的本地口径。Alpha参考分使用官方历史逐例中位时间，不是组织方实际榜单或隐藏测试成绩。上游已更新核对，当前仓库官方评分器与上游一致。

## 文件介绍

| 文件或目录 | 内容 |
|---|---|
| final_v020/ | 原最终版别名、指纹及对应结果 |
| initial_v048/ | 精确几何版本别名、指纹及结果 |
| initial_v049/ | 限时接触修复别名、指纹及结果 |
| initial_v050/ | ECBL房间交换别名、指纹及结果 |
| 各方案a100/<批次>/round_*/ | 每轮评测配置、原官方摘要/诊断与逐例评分 |
| a100/<批次>/config.json | 事先固定的顺序、环境、源/数据/权重指纹 |
| a100/<批次>/summary.json | 全部12次运行的原始统计 |
| a100/<批次>/monitor.json | 显存、计算进程及节点负载记录 |
| a100/<批次>/comparison.json | 三轮统计与公式项汇总 |
| a100/<批次>/per_case.csv | 全部1200例独立复核的数值 |
| a100/<批次>/RESULTS.md | 本次A100结果、范围、条件和局限 |
| run_a100.py | 仅单A100环境可运行的三轮正式测试驱动 |
| summarize_a100.py | 独立复核已保存分数并统计全部轮次 |
| repository_state_a100.json | 本机与最新远程分支状态、上游官方文件差异核对 |
| CPU_ARCHIVE_20261202.md | 原有其他设备测量的说明，仅保留档案，不混入本次结果 |
| comparison.json/csv、per_case_comparison.csv、casewise_vs_v020.json | 当前A100三轮主汇总、1200例和逐题对比 |
| 各方案根目录旧摘要、batches/20261202_220206/ | 历史测量归档，不与A100合算 |
| run_comparison.py、batches/ | 原有比较工具与批次，保留来源 |
| .gitignore、.gitattributes | 完整坐标/日志忽略规则与证据字节保护 |

已完成[本次A100三轮完整结果](a100/a100_20261202_222752/RESULTS.md)：1200次全部硬合法、非负且重评分一致，700次资源采样未发现外来GPU进程。每次使用新批次，不覆盖已有测试。


三轮固定轮换顺序、每组每轮完整100例，全部结果均保留；表为三轮均值和范围，未选择最快/最低分一轮。Alpha为官方历史逐例时间参考，不是组织方榜单。

| 方法 | 本地R=1均值 | 本地范围 | Alpha参考均值 | Alpha范围 | solve秒均值 | 合法数 |
|---|---:|---|---:|---|---:|---:|
| final_v020 | 1.044643165 | 1.044453063～1.044923191 | 0.739502149 | 0.739094779～0.739786996 | 96.908 | 300/300 |
| initial_v048 | 1.035868082 | 1.035703426～1.036077156 | 0.730608571 | 0.729865768～0.731965125 | 84.877 | 300/300 |
| initial_v049 | 1.035265665 | 1.034305764～1.037025628 | 0.728501767 | 0.726963474～0.729337628 | 77.894 | 300/300 |
| initial_v050 | 1.033055467 | 1.033026872～1.033088156 | 0.726797152 | 0.726261010～0.727455114 | 78.563 | 300/300 |

同一A100、同一权重、同一原始公开数据、2线程、固定种子；每次独立完整solve，CUDA结果回到主机后才进入几何与返回。原官方time.time计时和初始化排除口径保持；全部1200例保存坐标后重评分，并从原始诊断独立复算全部本地/含时分。

共享服务器的其他硬件资源无法完全独占。显存/负载监测未发现选定GPU有其他计算进程，监测无错误；不能由三轮小差值推断统计显著性，也不能把独立求解当作共享初值消融。


## A100复现

在hina的仓库根目录，用匹配官方要求的隔离依赖运行；每次必须新建批次，不覆盖旧结果：

```bash
COURSE_DIR="$HOME/芯片设计自动化"
export CUDA_VISIBLE_DEVICES=GPU-be0df8ba-d9a9-5853-f1af-ff6955956315
export FLOORSET_DEVICE=cuda:0
export PYTHONPATH="$COURSE_DIR/environments/a100-official-deps"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export XDG_CACHE_HOME="$COURSE_DIR/cache" MPLCONFIGDIR="$COURSE_DIR/cache/matplotlib"
export NUMBA_CACHE_DIR="$COURSE_DIR/cache/numba" TMPDIR="$COURSE_DIR/tmp"
flock -n "$COURSE_DIR/tmp/a100-model-test.lock" "$COURSE_DIR/.venv/bin/python" -B \
  project/model_test/run_a100.py --batch <新批次名称>
"$COURSE_DIR/.venv/bin/python" -B project/model_test/summarize_a100.py --batch <同一批次名称>
```

所需固定包与实际版本均记录在本批config.json；启动前检查官方依赖。历史CPU运行入口run_comparison.py不用于本次A100测试。

环境不合规的首次批次[a100_20261202_222144](a100/a100_20261202_222144/ENVIRONMENT_INVALIDATED.json)保留且整体不采用；合规批次为a100_20261202_222752。后者1200题从原诊断独立复算一致，700次资源采样无外来GPU进程。原官方verbose=True设置保留，solve内打印计入实际时间；运行时限会影响候选，三轮复测并非隐藏集结论。

## 缩短时间基准后的加速验证

新增 [最终时间参考情景](timing_reference/README.md) 根据官方演示稿与 Alpha 表建立明确假设的估分条件；原 Alpha 表和四方案历史结果保持。新的 [加速验收](acceleration/README.md) 配对 v050 与仅编译初始合法化的 v057，完整三轮后独立核算，结果不与上表混合。

新增文件：run_acceleration_a100.py 为三轮测试驱动；summarize_acceleration.py 为600例独立复算；timing_reference/score_scenarios.py 为五种分母情景计算；timing_reference/sources.json、alpha_top5.csv、estimated_final_medians.csv 分别记录资料指纹、原 Alpha 前五表和估算分母。acceleration/README.md 列明每轮摘要、诊断、原始坐标和全部评分的文件职责。

## 循环优化验收

[loop_opt/README.md](loop_opt/README.md)记录固定v057质量参照、5%上限、内部版本循环和冻结后的完整三轮验收。该目录的 `GOAL.md` 是目标与停止规则，`METHOD.md` 解释加速方法，`FINAL_SELECTION.json` 固定最终内部选择；`run_final.py` 驱动三个方案各三轮完整100题，`summarize_final.py` 独立复算全部900题，`init_audit.py` 单列新进程初始化。各批次 `config.json`、`summary.json`、`comparison.json`、`monitor.json`、`per_case.csv` 和 `RESULTS.md` 分别保存指纹、全部轮次、采用检验、资源、逐题公式和完整报告。`internal_evidence/` 保留所有内部候选与失败的无坐标记录，原坐标只在服务器保留。

## 35秒完整solve验收

[target35/README.md](target35/README.md)记录v57/v73/v124单A100三轮900次，v124均值33.175秒、最高33.280秒；布局Cost相对固定v57增加1.224%，主时间估分较v73降低6.21%。`METHOD.md`解释实现，`SELECTION.json`固定公开前选择，`run_a100.py`执行完整协议，`summarize.py`核验全部公式与35秒/5%条件，`check_backend.py`和`BACKEND_ENV_VALIDATED.json`核验隔离0.11.1与原0.9，`init_audit.py`单列初始化，`INTERNAL_RESULTS.md`保留失败/选型；批次`RESULTS.md`、`comparison.json`、`ADOPTION.json`、`FORMULA_TERMS.json`、`monitor.json`与`per_case.csv`分别提供报告、统计、采用、公式、资源和逐题证据。

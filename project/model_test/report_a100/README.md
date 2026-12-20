# 课程项目补充实验

本批次在同一张 A100 80GB PCIe 上复测 v160，另外用独立入口检验初值、房间排序和各阶段开销。所有对照只供实验使用。发布入口、配置、数据、权重与官方评测器保持不变。

## 2026 年 12 月 20 日的实测结果

| 初值和追加动作排序 | 硬合法 | 三类软违反均为零 | 本地 Cost | 100 题用时，均值 ± 样本标准差 | 估算 T | 含时情景 Cost |
|---|---:|---:|---:|---:|---:|---:|
| 解析初值 + Q | 300/300 | 42/300 | 1.986765 | 28.307 ± 0.119 s | 0.700375 | 1.391460 |
| Transformer + 规则 | 300/300 | 228/300 | 1.055140 | 17.120 ± 2.286 s | 0.701584 | 0.740433 |
| v160 原版 | 300/300 | 229/300 | 1.054746 | 18.251 ± 0.424 s | 0.702725 | 0.741502 |

同一父布局上，规则和 Q 分别接受 21、25 次动作。相对规则，Q 在 3 题改善、97 题持平。按同父试验的加权差，86 号题贡献约 77.8%。追加动作对分数的影响很小，计入假定时间后独立运行的两种排序名次反转。三轮来自同一模型，不能据此推断隐藏集优劣。

原版三轮在独立进程中求解和计时。诊断平均合计 17.247 秒，输入与合法化 10.141 秒，几何精修 5.624 秒，前向 0.982 秒，基础交换与追加探测合计 0.428 秒，其余 0.071 秒。各项独立舍入。诊断对应独立的三个重复，不能用这个总数替代原版的 18.251 秒。

本次服务器基础提交为 `d4fcecc`，与公开发布快照 `992a37b` 的求解器入口和权重相同。和上一次原规模测试相比，官方比较键相同。887 个共同指纹里只有生成文档索引的 `project/scripts/update_file_inventory.py` 不同，200 个验证数据文件全部一致。测试前后指纹一致。371 次采样未见其他计算进程占用所选卡。逐题原始记录保留在课程服务器的私有项目目录内。

## 测试设计

- 每个入口先测试 0、49、99 号题。正式评测按 v160、解析初值、规则排序的顺序开始，每轮把第一个移到末尾。每项各跑三个新进程，每进程按原编号完成官方公开验证集的 100 题。种子为 20261011，CPU 数值库限制为两个计算线程。整个过程只暴露一张 A100，约每两秒记录该卡的计算进程。共享主机的 CPU 负载仍可能影响计时。
- 每个正式进程通过 [test_optimizer.py](../../scripts/test_optimizer.py) 调用官方评测，额外检查坐标非负并对保存的矩形重新评分。只累计官方记录的完整 `solve` 墙钟时间。构造、数据加载、保存和重评分均在该区间外。每题的时间预算可能改变几何搜索过程，三个重复衡量同一训练结果的运行波动。
- **解析初值**用加权图拉普拉斯方程、已知端点和网格正则取代位置预测，形状从正方形起步，方向和接触 logits 归零。测试时仍保留原解码、合法化、几何精修和 Q 搜索。为保持构造行为一致，父类仍加载权重，真实样例不经过初始网络。对照检验四类预测合在一起的作用。
- **规则排序**按原菜单顺序逐项尝试，遇到第一个合格动作即停。与学习排序均最多试探 12 次。独立运行中的父布局可能受计时影响。
- **分段诊断**在每轮三个正式进程结束后另开新进程。模型前向两端同步 CUDA。以原程序的首段统计减去前向时间，得到包含输入编码、数据传输、解码与合法化的合计。单列几何精修、基础交换、追加动作与其余开销。单题内部时钟停止后，在同一父布局上重放规则和学习排序。核对候选数量、学习重放坐标、接受状态和试探数。每种中间布局另用原评测器按时间因子 1 计分。诊断进程含回放与写文件，严禁把它的外层计时混入正式成绩。
- 先按每题的原始差距、违反和时间计算，再按 `exp(N/12)` 聚合。[时间情景脚本](../timing_reference/score_scenarios.py) 采用逐题 Alpha 中位数乘以 `25.17/96.4282608`。这个假定比例来自两个公布子集的最短总时间。含时间情景只用于敏感性分析，无法代表隐藏集或排行榜。按题比较先取三轮均值，绝对差不超过 0.000001 记为持平。

## 第 4.5 节的官方算法基线

我们选用官方 [optimizer_template.py](../../../iccad2026contest/optimizer_template.py) 的 `MyOptimizer` 做独立对照。它通过 B* 树模拟退火优化 $L+0.01A$。初温 100，每档尝试 20 次旋转或删除后重新插入，温度逐档乘 0.9，降到 1 或以下时停止。模板用指定宽高初始化，但允许旋转固定形状模块，且没有固定预放置位置。实验保留原代码和参数，没有加装 v160 的修复步骤。评测器的 `--baseline` 用于提取计分参照，运行模板才会得到算法基线的实测结果。

按主实验预先选定的接口检查题号，两个求解器各用独立进程按 0、49、99 的顺序求解一次。v160 使用原先 `report01/smoke/v160/run` 的独立记录，官方模板使用本次 `bstar01/smoke` 的记录。两者在同一台服务器的不同时段运行。两份 `comparison_key` 一致，覆盖样例、数据文件、评测代码、环境、种子和线程数。模板在 CPU 上运行，v160 另用一张 A100。每题用时为单次完整 `solve` 墙钟时间，加载与重评分另计。复核六个布局的保存坐标后，合法性和代价均与首次评测一致。

| 题号 | 模块数 | B* 树本地代价 | v160 本地代价 | B* 树用时（秒） | v160 用时（秒） | 模板移动的预放置模块数 | 模板改变规定宽高的模块数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 21 | 10 | 1.044005 | 2.785 | 0.133 | 1 | 0 |
| 49 | 70 | 10 | 1.083019 | 15.347 | 0.383 | 4 | 4 |
| 99 | 120 | 10 | 1.037102 | 187.881 | 0.646 | 6 | 5 |

三题中两种算法都无重叠与面积违反。官方模板在三题中均违反预放置要求，故每题计 10 分。最后两列按模块统计，允许同一模块同时违反两项，官方固定几何检查按并集计数，三题分别为 1、5、7。v160 三题均合法。第 49 和 99 题仍各有一次软违反。单次运行、硬约束罚分及硬件使用方式的差异限制了结论，这三题不能代表全套胜率或平均加速比。三题记录不并入原有的 900 次完整版测试，也不使用中断的全量模拟退火任务数据。

### 复核与复测

在仓库根目录运行 `python project/model_test/report_a100/bstar.py`，用标准库校验两组记录、复算逐题代价与第 4.5 节的时间敏感性。完整复测以下列命令为例，使用与主实验一致的课程环境，配置 `PYTHONPATH`、单卡可见性及依赖，使用新的批次目录。优化器模板在本地按原样复制到传统路线的测试入口，不修改官方目录。第一次创建入口后，重复测试前核对文件内容。命令不对模板启用 `--require-feasible`，从而保留不可行结果。

```sh
set -eu
D=project/model_test/report_a100
V=project/traditional/experiments/versions/report_official_bstar
OUT="$D/runs/repeat-bstar"
if [ ! -d "$V" ]; then
  mkdir "$V"
  printf '%s\n' '# Official B*-tree SA' 'Unmodified template. Rotations and preplaced coordinates are not restricted.' >"$V/DESIGN.md"
  cp iccad2026contest/optimizer_template.py "$V/my_optimizer.py"
fi
cmp iccad2026contest/optimizer_template.py "$V/my_optimizer.py"
mkdir -p "$D/runs"
mkdir "$OUT"
run_three_cases() {
  ../.venv/bin/python -B project/scripts/test_optimizer.py --case-ids 0 49 99 \
    --threads 2 --seed 20261011 --no-snapshot "$@"
}
run_three_cases --optimizer "$V/my_optimizer.py" --export-dir "$OUT/smoke"
run_three_cases --optimizer project/ml/initial_placement/experiments/versions/v160_ecbl_room_q/my_optimizer.py \
    --require-feasible --export-dir "$OUT/v160"
../.venv/bin/python -B "$D/bstar.py" --collect "$OUT/smoke" "$OUT/v160" "$OUT/bstar.json"
```

补测时复用了相同三题的 v160 结果。复用时将最后一条命令中的第二个输入目录改为 `"$D/runs/report01/smoke/v160/run"`，跳过 v160 运行命令即可。原始 `summary.json`、`solutions.json` 和 `rescore.json` 留在私有课程目录。提交的标量证据不含布局坐标。

## 文件介绍

| 文件 | 用途 |
|---|---|
| [bstar.py](bstar.py) | 从两组已保存输出核对布局、导出标量，或仅用标准库复算第 4.5 节的三题对照和时间敏感性 |
| [evidence/bstar.json](evidence/bstar.json) | 三道原规模题两种求解器的实测代价、用时、违规原因、重评分结果及校验值 |
| [run.py](run.py) | 固定单卡与环境、入口、权重和数据指纹，轮转启动官方测试并记录监控结果 |
| [extract.py](extract.py) | 完成后核对历史指纹、复评分阶段布局，调用原始评分与估分脚本导出逐题统计 |
| [summarize.py](summarize.py) | 用标准库复核校验和、逐题分数、试探预算、计时之和以及输出聚合 |
| [evidence/public.csv](evidence/public.csv) | 三种独立配置九轮共 900 行，含本地分、软违反、质量与时间分项 |
| [evidence/paired.csv](evidence/paired.csv) | 300 行配对记录，含五组中间布局的本地分和违反、各阶段耗时、实际试探与接受数 |
| [evidence/summary.json](evidence/summary.json) | 三轮均值、标准差、逐题对照、按规模分组和案例数据 |
| [evidence/audit.json](evidence/audit.json) | 软件版本、输入与算法指纹核对结果、运行顺序、原始记录校验和、GPU 监控汇总 |
| [.gitattributes](.gitattributes) | 统一逐题数据和脚本换行符，支持跨平台校验 |
| [.gitignore](.gitignore) | 排除原坐标、临时回放及运行日志 |

三个实验入口在 `project/ml/initial_placement/experiments/versions/` 下，与发布入口同级。每个入口的 `DESIGN.md` 说明改动范围，`CHECKPOINTS.json` 引用原权重。

| 实验 | 代码 | 设计 | 权重清单 |
|---|---|---|---|
| 解析初值 | [my_optimizer.py](../../ml/initial_placement/experiments/versions/report_laplacian/my_optimizer.py) | [DESIGN.md](../../ml/initial_placement/experiments/versions/report_laplacian/DESIGN.md) | [CHECKPOINTS.json](../../ml/initial_placement/experiments/versions/report_laplacian/CHECKPOINTS.json) |
| 规则排序 | [my_optimizer.py](../../ml/initial_placement/experiments/versions/report_rule/my_optimizer.py) | [DESIGN.md](../../ml/initial_placement/experiments/versions/report_rule/DESIGN.md) | [CHECKPOINTS.json](../../ml/initial_placement/experiments/versions/report_rule/CHECKPOINTS.json) |
| 分段诊断 | [my_optimizer.py](../../ml/initial_placement/experiments/versions/report_profile/my_optimizer.py) | [DESIGN.md](../../ml/initial_placement/experiments/versions/report_profile/DESIGN.md) | [CHECKPOINTS.json](../../ml/initial_placement/experiments/versions/report_profile/CHECKPOINTS.json) |

## 复算与复现

在仓库根目录用 Python 3.10 或更高版本执行以下命令，即可根据提交的标量证据重新生成报告统计和图表。无需 GPU、数据下载或权重。

```sh
python project/model_test/report_a100/summarize.py
python project/report/figures.py
```

完整重测依赖本课程服务器的目录布局与已校验的独立 Clarabel 后端。先按 [复现指南](../../GUIDE.md) 配置环境。在仓库根目录用课程环境 Python 启动，批次名不能重复。以下命令中的 `repeat01` 是新批次名，报告使用的原始批次为 `report01`。

```sh
D=project/model_test/report_a100
../.venv/bin/python -B "$D/run.py" repeat01
PYTHONPATH=../environments/a100-official-deps ../.venv/bin/python -B "$D/extract.py" repeat01
../.venv/bin/python -B "$D/summarize.py" "$D/runs/repeat01/export"
```

服务器端 `runs/<批次>/` 内的 `config.json` 保存原始输入和程序指纹，`monitor.json` 保存时序采样，`completed.json` 标志通过校验。`r1/` 至 `r3/` 各含四个进程子目录。`run/solutions.json`、`run/summary.json`、`run/diagnostics.json`、`run/rescore.json` 和 `profile/trace.jsonl` 供复查，`example.json` 只用于核对报告插图。只有 `export/` 中的四份标量文件进入本仓库。

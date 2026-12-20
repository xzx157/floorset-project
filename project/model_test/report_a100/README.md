# 课程项目补充实验

本批次在同一张 A100 80GB PCIe 上复测 v160，另外用独立入口检验初值、房间排序和各阶段开销。所有对照只供实验使用。发布入口、配置、数据、权重与官方评测器保持不变。

## 报告数据与复算

表 1 和表 4 采用 `report01` 的 900 行[独立求解记录](evidence/public.csv)，筛选 `variant=v160` 得到原版三轮共 300 行。表 2 来自另外 300 行[同父回放](evidence/paired.csv)，表 3 与布局表示对照来自 [2,100 行消融数据](evidence/modules.csv)。[实验配置](evidence/audit.json)列出运行环境、种子、线程、顺序、权重和文件指纹。[求解器快照](https://github.com/xzx157/floorset-project/tree/992a37b781728974d245b9457718aaacd8de6a82/project)里的 1.055323 和 16.003 秒属于 [12 月 16 日发布测试](../README.md)。该批保留作历史对照，不并入报告。

在仓库根目录用 Python 3.10 或更高版本执行以下命令。脚本只读，校验指纹并复算表 1 至表 4，另列内部验证结果与按题收益。无需 GPU、权重或私有日志。

```sh
python -B project/model_test/report_a100/verify_report.py
```

## 2026 年 12 月 20 日的实测结果

| 初值和追加动作排序 | 硬合法 | 三类软违反均为零 | 本地 Cost | 100 题用时，均值 ± 样本标准差 | 估算 T | 含时情景 Cost |
|---|---:|---:|---:|---:|---:|---:|
| 解析初值 + Q | 300/300 | 42/300 | 1.986765 | 28.307 ± 0.119 s | 0.700375 | 1.391460 |
| Transformer + 规则 | 300/300 | 228/300 | 1.055140 | 17.120 ± 2.286 s | 0.701584 | 0.740433 |
| v160 原版 | 300/300 | 229/300 | 1.054746 | 18.251 ± 0.424 s | 0.702725 | 0.741502 |

同一父布局上，规则和 Q 分别接受 21、25 次动作。相对规则，Q 在 3 题改善、97 题持平。按同父试验的加权差，86 号题贡献约 77.8%。追加动作对分数的影响很小，计入假定时间后独立运行的两种排序名次反转。三轮来自同一模型，不能据此推断隐藏集优劣。

同父回放先按题平均三轮，Q 在 53、57、86 题改善。独立完整求解的三轮均值中，Q 的本地代价低 0.037%，求解时间长 6.61%。按缩放情景，规则代价反而低 0.001069。仅三轮无法把用时差完全归因于动作排序。[125 题内部验证](../../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/TRAINING.json)中规则为 1.193546，Q 为 1.195367，未观察到稳定的泛化优势。

原版三轮在独立进程中求解和计时。诊断平均合计 17.247 秒，输入与合法化 10.141 秒，几何精修 5.624 秒，前向 0.982 秒，基础交换与追加探测合计 0.428 秒，其余 0.071 秒。各项独立舍入。诊断对应独立的三个重复，不能用这个总数替代原版的 18.251 秒。

本次服务器基础提交为 `d4fcecc`，与公开发布快照 `992a37b` 的求解器入口和权重相同。和上一次原规模测试相比，官方比较键相同。887 个共同指纹里只有生成文档索引的 `project/scripts/update_file_inventory.py` 不同，200 个验证数据文件全部一致。测试前后指纹一致。371 次采样未见其他计算进程占用所选卡。逐题原始记录保留在课程服务器的私有项目目录内。

## 表 4 的三种时间情景

| 参考时间 | P | Q_geo | T | 含时 Cost | T 达下限次数 |
|---|---:|---:|---:|---:|---:|
| Alpha | 1.015193 | 1.038588 | 0.700000 | 0.738322 | 300/300 |
| Beta 同编号 | 1.015193 | 1.038588 | 0.700003 | 0.738325 | 297/300 |
| 缩放时间 | 1.015193 | 1.038588 | 0.702725 | 0.741502 | 273/300 |

三行复用相同的公开验证布局和实测时间。[Alpha 中位数](../../docs/official/alpha_median_runtimes.csv)对应相同题目。[官方 Beta 说明](https://drive.google.com/file/d/19BvzEwQ_6yZMEiQ7SaUfJht5MqP16PH6/view)确认 Beta 使用另一组隐藏题，仅按 `test_id` 0–99 借用[官方时间分母](https://drive.google.com/file/d/1NqbQLFai8jJ_l17AMDvEUdNmI1NJ7tpQ/view)。编号相同不能证明布局或难度相同。原始 Beta CSV 的 SHA-256 为 `79e5639d7444dc7298171abe8f5fce7e171c66ae9defdd39420ce2c4183f8fbd`，仓库仅统一换行符。缩放时间情景取 Alpha 中位数的 25.17/96.4282608（约 26.1%）。两个已公布子集的最短总用时之比不能确定各题中位数的变化。三种情景均不提供隐藏集分数或排名。

## 测试设计

- 每个入口先测试 0、49、99 号题。正式评测按 v160、解析初值、规则排序的顺序开始，每轮把第一个移到末尾。每项各跑三个新进程，每进程按原编号完成官方公开验证集的 100 题。种子为 20261011，CPU 数值库限制为两个计算线程。整个过程只暴露一张 A100，约每两秒记录该卡的计算进程。共享主机的 CPU 负载仍可能影响计时。
- 每个正式进程通过 [test_optimizer.py](../../scripts/test_optimizer.py) 调用官方评测，额外检查坐标非负并对保存的矩形重新评分。只累计官方记录的完整 `solve` 墙钟时间。构造、数据加载、保存和重评分均在该区间外。每题的时间预算可能改变几何搜索过程，三个重复衡量同一训练结果的运行波动。
- **解析初值**用加权图拉普拉斯方程、已知端点和网格正则取代位置预测，形状从正方形起步，方向和接触 logits 归零。测试时仍保留原解码、合法化、几何精修和 Q 搜索。为保持构造行为一致，父类仍加载权重，真实样例不经过初始网络。对照检验四类预测合在一起的作用。
- **规则排序**按原菜单顺序逐项尝试，遇到第一个合格动作即停。与学习排序均最多试探 12 次。独立运行中的父布局可能受计时影响。
- **分段诊断**在每轮三个正式进程结束后另开新进程。模型前向两端同步 CUDA。以原程序的首段统计减去前向时间，得到包含输入编码、数据传输、解码与合法化的合计。单列几何精修、基础交换、追加动作与其余开销。单题内部时钟停止后，在同一父布局上重放规则和学习排序。核对候选数量、学习重放坐标、接受状态和试探数。每种中间布局另用原评测器按时间因子 1 计分。诊断进程含回放与写文件，严禁把它的外层计时混入正式成绩。
- 先按每题的原始差距、违反和时间计算，再按 `exp(N/12)` 聚合。[时间情景脚本](../timing_reference/score_scenarios.py) 采用逐题 Alpha 中位数乘以 `25.17/96.4282608`。这个假定比例来自两个公布子集的最短总时间。含时间情景只用于敏感性分析，无法代表隐藏集或排行榜。按题比较先取三轮均值，绝对差不超过 0.000001 记为持平。

## 第 4.3 节的独立消融

冻结 v160 的权重，在同一张 A100 80 GB PCIe 上跑完整控制和八个单项变体。先检查 0、49、99 题，另开进程做 100 题配对测试。每题只读取官方输入，先求解，再由独立脚本对保存的矩形调用官方评测器。所有实验固定 $T=1$，按 $\exp(n/12)$ 加权，代价越低越好。73 次单卡采样未见其他计算进程，测试前后指纹相同。插桩运行包含多份布局回放，不进入正式计时。

### 第一阶段

在合法化结束、几何精修开始前取结果。100 个控制布局与原诊断第一轮逐坐标一致。所有 900 个布局均通过硬约束。报告表 3 与下表的增量均相对于同阶段控制，升降按逐题差超过 $10^{-6}$ 统计。

| 单项改动 | 加权代价 | 增量 | 升 / 降 / 平 |
|---|---:|---:|---:|
| 完整配置 | 1.179017 | 0 | 0 / 0 / 100 |
| 屏蔽归一化连线权重 | 1.466683 | +0.287666 | 89 / 11 / 0 |
| 屏蔽共享同形组 | 1.206494 | +0.027477 | 52 / 48 / 0 |
| 屏蔽共享接触组 | 1.246599 | +0.067582 | 60 / 40 / 0 |
| 屏蔽组与成员关系 | 1.212244 | +0.033228 | 45 / 55 / 0 |
| 屏蔽全局连接 | 1.210677 | +0.031661 | 52 / 48 / 0 |
| 两次构树均去掉接触分数 | 1.168717 | −0.010299 | 21 / 22 / 57 |
| 单轮固定惩罚 3000 | 1.274405 | +0.095388 | 90 / 10 / 0 |
| 定尺寸扫描线替代 Clarabel 投影 | 3.133746 | +1.954730 | 100 / 0 / 0 |

- **关系注意力**　每次仅在前向时把关系张量的一个通道置零，保留节点特征、类型、解码器和几何约束。测得的是冻结模型对该通道的依赖，不能相加或外推至重新训练。组与成员通道被屏蔽时，55 题变好，但按题目规模加权后总体变差。按全套权重归一化，最大的 20 题贡献 0.031508，约占净增量的 95%。
- **接触树**　保留距离项，在连续优化前后构造 MST 时都将接触分数置零。加权结果略优，其中第 99 题从 1.143123 降至 1.045009，约占总差值的 76%。现有证据不足以认定该分数必需。接触组关系通道是另一项输入。
- **惩罚与投影**　单轮从相同起点直接用 3000，最多 340 次迭代，对照按 30、300、3000 分配 80、120、140 次。扫描线版对连续解只平移模块，保留原有初值保底、合法性复查、接触修复和自适应重试。因此各组实际迭代数和重启次数可以不同。相对这一修复流程，Clarabel 联合投影的加权代价降低 62.4%，比较包含约束建模及尺寸自由度的影响。

### 局部搜索表示

取表 2 的三轮共 300 个基础搜索后父布局，每种表示重用相同父布局、触发条件、规则排序、每次至多 96 个候选、12 次试探和相同验收代码。只替换可选目标空间，保留共同解码器。第一个对照仅把实际模块矩形当作可交换的槽。第二个对照保留这些槽，并在每个模块的左右边界处竖切外框，逐条提取未占用区间作为空槽。按题先对三轮求平均再比较。

| 表示 | 候选 | 试探 | 接受 | 加权代价 |
|---|---:|---:|---:|---:|
| 无追加动作 | 0 | 0 | 0 | 1.056345 |
| 仅模块槽 | 2765 | 531 | 16 | 1.055493 |
| ECBL | 3801 | 522 | 21 | 1.055436 |
| 模块槽加竖切空白 | 4020 | 509 | 25 | 1.054911 |

[v160 入口](../../ml/initial_placement/experiments/versions/v160_ecbl_room_q/my_optimizer.py)沿用基础搜索的 ECBL 房间，在父布局未改变时复用分区，并为 Q 排序提供已占用槽和空槽。[冻结后的消融](module_replay.py)只比较相同规则排序下的空间划分，未在竖切空白上训练或测试 Q 策略。ECBL 的 300 次规则回放全部复现原坐标。相对仅模块槽，ECBL 在 4 题更优、2 题更差。竖切法只在 74、86 题优于 ECBL，其他 98 题持平。该比较反映追加搜索的空间表示差异，不能推广到完整的 B* 树或序列对求解器。三轮复用同一组题目。

## 第 4.6 节的官方算法基线

我们选用官方 [optimizer_template.py](../../../iccad2026contest/optimizer_template.py) 的 `MyOptimizer` 做独立对照。它通过 B* 树模拟退火优化 $L+0.01A$。初温 100，每档尝试 20 次旋转或删除后重新插入，温度逐档乘 0.9，降到 1 或以下时停止。模板用指定宽高初始化，但允许旋转固定形状模块，且没有固定预放置位置。实验保留原代码和参数，没有加装 v160 的修复步骤。评测器的 `--baseline` 用于提取计分参照，运行模板才会得到算法基线的实测结果。

按主实验预先选定的接口检查题号，两个求解器各用独立进程按 0、49、99 的顺序求解一次。v160 使用原先 `report01/smoke/v160/run` 的独立记录，官方模板使用本次 `bstar01/smoke` 的记录。两者在同一台服务器的不同时段运行。两份 `comparison_key` 一致，覆盖样例、数据文件、评测代码、环境、种子和线程数。模板在 CPU 上运行，v160 另用一张 A100。每题用时为单次完整 `solve` 墙钟时间，加载与重评分另计。复核六个布局的保存坐标后，合法性和代价均与首次评测一致。

| 题号 | 模块数 | B* 树本地代价 | v160 本地代价 | B* 树用时（秒） | v160 用时（秒） | 模板移动的预放置模块数 | 模板改变规定宽高的模块数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 21 | 10 | 1.044005 | 2.785 | 0.133 | 1 | 0 |
| 49 | 70 | 10 | 1.083019 | 15.347 | 0.383 | 4 | 4 |
| 99 | 120 | 10 | 1.037102 | 187.881 | 0.646 | 6 | 5 |

三题中两种算法都无重叠与面积违反。官方模板在三题中均违反预放置要求，故每题计 10 分。最后两列按模块统计，允许同一模块同时违反两项，官方固定几何检查按并集计数，三题分别为 1、5、7。v160 三题均合法。第 49 和 99 题仍各有一次软违反。单次运行、硬约束罚分及硬件使用方式的差异限制了结论，这三题不能代表全套胜率或平均加速比。三题记录不并入原有的 900 次完整版测试，也不使用中断的全量模拟退火任务数据。

### 复核与复测

在仓库根目录运行 `python project/model_test/report_a100/bstar.py`，用标准库校验两组记录、复算逐题代价与时间敏感性。完整复测以下列命令为例，使用与主实验一致的课程环境，配置 `PYTHONPATH`、单卡可见性及依赖，使用新的批次目录。优化器模板在本地按原样复制到传统路线的测试入口，不修改官方目录。第一次创建入口后，重复测试前核对文件内容。命令不对模板启用 `--require-feasible`，从而保留不可行结果。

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
| [module_run.py](module_run.py) | 单卡运行第一阶段对照与消融，校验指纹并监测 GPU |
| [module_replay.py](module_replay.py) | 构造两种替代槽表示，对每个父布局回放并调用官方评测器 |
| [verify_report.py](verify_report.py) | 核对逐题数据、三轮均值、配对差异、消融与三种时间情景 |
| [evidence/beta_medians.csv](evidence/beta_medians.csv) | 官方 Beta 隐藏题的逐题中位用时和最大用时，复算只读取中位数 |
| [module_scores.py](module_scores.py) | 校验代码、数据和父布局代价，复算消融增量、升降题数与接受数 |
| [evidence/modules.csv](evidence/modules.csv) | 900 个第一阶段布局、300 个父布局和 900 个搜索结果的逐题标量 |
| [evidence/modules.json](evidence/modules.json) | GPU、种子、采样、原始记录及脚本校验和、精确复现次数 |
| [bstar.py](bstar.py) | 从两组已保存输出核对布局、导出标量，或仅用标准库复算第 4.6 节的三题对照和时间敏感性 |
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

四个实验入口在 `project/ml/initial_placement/experiments/versions/` 下，与发布入口同级。每个入口的 `DESIGN.md` 说明改动范围，`CHECKPOINTS.json` 引用原权重。

| 实验 | 代码 | 设计 | 权重清单 |
|---|---|---|---|
| 解析初值 | [my_optimizer.py](../../ml/initial_placement/experiments/versions/report_laplacian/my_optimizer.py) | [DESIGN.md](../../ml/initial_placement/experiments/versions/report_laplacian/DESIGN.md) | [CHECKPOINTS.json](../../ml/initial_placement/experiments/versions/report_laplacian/CHECKPOINTS.json) |
| 规则排序 | [my_optimizer.py](../../ml/initial_placement/experiments/versions/report_rule/my_optimizer.py) | [DESIGN.md](../../ml/initial_placement/experiments/versions/report_rule/DESIGN.md) | [CHECKPOINTS.json](../../ml/initial_placement/experiments/versions/report_rule/CHECKPOINTS.json) |
| 分段诊断 | [my_optimizer.py](../../ml/initial_placement/experiments/versions/report_profile/my_optimizer.py) | [DESIGN.md](../../ml/initial_placement/experiments/versions/report_profile/DESIGN.md) | [CHECKPOINTS.json](../../ml/initial_placement/experiments/versions/report_profile/CHECKPOINTS.json) |
| 模块消融 | [my_optimizer.py](../../ml/initial_placement/experiments/versions/report_modules/my_optimizer.py) | [DESIGN.md](../../ml/initial_placement/experiments/versions/report_modules/DESIGN.md) | [CHECKPOINTS.json](../../ml/initial_placement/experiments/versions/report_modules/CHECKPOINTS.json) |

## 复算与复现

在仓库根目录用 Python 3.10 或更高版本执行以下命令，即可根据提交的标量证据重新生成报告统计和图表。无需 GPU、数据下载或权重。

```sh
python project/model_test/report_a100/summarize.py
python project/model_test/report_a100/module_scores.py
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

模块消融使用私有目录下原有的 `runs/report01/config.json` 和三轮 `profile/trace.jsonl`。以下为复用该批父布局的重测命令。若只需核对已报告数值，使用上面的标准库复算脚本即可。原始消融批次为 `modules01`，新的批次写入独立目录。

```sh
D=project/model_test/report_a100
../.venv/bin/python -B "$D/module_run.py" repeat_modules
../.venv/bin/python -B "$D/module_replay.py" repeat_modules
../.venv/bin/python -B "$D/module_scores.py" "$D/runs/repeat_modules"
```

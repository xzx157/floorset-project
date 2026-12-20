# The FloorSet Challenge 课程项目报告

本报告面向 VLSI CAD 课程。中英文两版均采用 ACM 会议双栏模板，保留中文署名。首页给出[源代码仓库](https://github.com/xzx157/floorset-project)、默认分支 `main` 和[固定的求解器快照](https://github.com/xzx157/floorset-project/tree/992a37b781728974d245b9457718aaacd8de6a82/project)。成员分工按仓库中可追踪的工作归纳。

## 按图 1 查阅第 3 节的实现

两版报告的第 2 页从左到右介绍 v160 的两个阶段。先看[求解器入口](../ml/initial_placement/experiments/versions/v160_ecbl_room_q/my_optimizer.py)和[完整调用顺序](../ml/initial_placement/experiments/versions/v160_ecbl_room_q/DESIGN.md)。入口继承已有的几何求解流程，下表链接到 v160 实际调用的文件。

| 图 1 与报告小节 | 代码与训练资料 | 如何减少求解时间 |
|---|---|---|
| 3.1 输入关系图 | [input.py](../ml/initial_placement/experiments/versions/v020_refined_reference/input.py) 构造节点、五类关系和同形组的尺寸映射 | 去掉填充引脚和无效边，所有编码层复用同一份关系偏置 |
| 3.2 Transformer 预测与训练 | [model.py](../ml/initial_placement/experiments/versions/v020_refined_reference/model.py) 定义编码器和解码器，[output.py](../ml/initial_placement/experiments/versions/v020_refined_reference/output.py) 恢复尺寸与坐标，[loss.py](../ml/initial_placement/experiments/versions/v020_refined_reference/loss.py) 实现监督和几何损失。[训练记录](../docs/TRANSFORMER_TRAINING.md)给出损失权重、数据核查与检查点选择 | 仅模块需要位置查询，每题只做一次网络前向计算 |
| 3.3 几何合法化 | [energy.py](../ml/initial_placement/experiments/versions/v157_lean_legalization/energy.py) 计算目标和梯度，[projection.py](../ml/initial_placement/experiments/versions/v158_sparse_projection/projection.py) 联合求解位置和形状，[legalize.py](../ml/initial_placement/experiments/versions/v142_single_quality17/legalize.py) 决定是否重试 | 编译并缓存几何内核，删除冗余分离约束，按需增加起点 |
| 3.4 局部搜索 | [基础搜索](../ml/initial_placement/experiments/versions/v050_ecbl_slot_search/search.py) 产生父布局，[rooms.py](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/rooms.py) 构造并解码候选，[train.py](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/train.py) 与 [policy.py](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/policy.py) 拟合线性 Q 模型并给动作排序 | 基础搜索至多 48 次。仅在贴边或接触仍有问题时追加至多 12 次试探，父布局未变时复用房间划分 |
| 3.5 输出布局 | [search.py](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/search.py) 的 `probe` 和 `refine` 验收追加动作并保留可行布局 | 先检查移动模块、软违反和质量上界，再做完整硬约束检查。首次成功即停 |

第 4 节的分阶段计时统计各模块的实际用时。没有逐项关闭上述优化进行计时，因此不能据此给单项优化分配加速比。

## 赛题与分数从哪里核对

两版第 1 页的第 2 节给出完整规则，第 3 页的第 4.2 节以第 57 题演示单题计算，第 4 页的第 4.4 节给出全套测试的时间估算，第 4.5 节分别比较官方算法基线和决赛前三名。表 1 和表 2 均使用官方本地口径。表 3 同时列出本地结果和两种含时估算。计分公式中的 $Q$ 表示布局质量，实验表中的“Q 排序”指第二阶段的动作价值模型。

| 要核对的内容 | 原始依据 |
|---|---|
| 任务、四项硬约束、三类软约束与数据划分 | [ICCAD 2026 题目页](https://www.iccad-contest.org/2026/Problems.html)中的 [Problem C 题面](https://drive.google.com/file/d/1gwb6eQo50tS9jITlo5b6Edg1oWYiHV5C/view)第 3–9 页和[比赛仓库说明](../../iccad2026contest/README.md) |
| 求解器可见的信息 | [优化器模板](../../iccad2026contest/optimizer_template.py)和[评测器的调用代码](../../iccad2026contest/iccad2026_evaluate.py#L852-L890)。训练标签 `fp_sol` 按宽、高、横坐标、纵坐标排列。返回值按横坐标、纵坐标、宽、高排列 |
| 可行性、违反计数、参考值与加权 | [检查与计分函数](../../iccad2026contest/iccad2026_evaluate.py#L153-L608)、[参考值提取](../../iccad2026contest/iccad2026_evaluate.py#L808-L835)和[本地计时处理](../../iccad2026contest/iccad2026_evaluate.py#L925-L945) |
| 计时范围与比赛运行要求 | [官方问答](https://drive.google.com/file/d/1aWoA-xS7mGR_ycrD0yXgN3dvPuU7kDRM/view)第 3、5、6、13–16、19、22、28 问和[提交指南](https://drive.google.com/file/d/1OiKhswOKrlLNStzUHt1IDN6Ej2kXXJNW/view)。比赛机器的 CUDA 版本按第 22 问更正为 13.0。报告第 4 节另列课程复测环境 |
| 时间参照 | [逐题 Alpha 中位数](../docs/official/alpha_median_runtimes.csv)、[Alpha 前五名](https://drive.google.com/file/d/1hwEo9sdY3OsBE3KDHEzCHmew5wRCXhXJ/view)、[官方结果幻灯片](https://docs.google.com/presentation/d/1bCZjtqhRrpI9rVWQosctad_-6BBl6i9E/edit)第 17–19 页、[情景计算脚本](../model_test/timing_reference/score_scenarios.py) |

### 复算第 57 题

按从零开始的编号取 `test_id=57`，对应 78 个模块。第 4.2 节的示例分为两次独立运行。

1. [配对诊断记录](../model_test/report_a100/evidence/paired.csv)的 `repeat=1` 记录了修复前后的状态。输入中有 25 个贴边要求，接触组和同形组的最大违反数分别为 12 和 3，故 $M=40$。父布局有一个接触组违反，$P=\exp(2/40)$。修复后 $P=1$。几何位置也随动作改变，因此前后的 $Q$ 各自计算。
2. [完整计时记录](../model_test/report_a100/evidence/public.csv)的 `repeat=1, variant=v160` 给出线长正差距 0.0055350056、面积正差距 0 和零软违反。本地代价为 1.0027675028。该次完整求解用时 0.21731114 秒。按缩放情景，中位时间取 $4.943\times25.17/96.4282608\approx1.290237$ 秒，$T=0.7$，估算代价约 0.701937。两次运行分别用来解释几何修复和计时，诊断插桩的用时未混入表 1 或表 3。

每轮都先算各题代价，再以 $\exp(n/12)$ 为权重求加权平均，最后对三轮取均值。评测器对参考线长和面积的相对差距采用 $(x-x_0)/\max(x_0,10^{-6})$，报告按本批数据的正参考值写成等价形式。数值实现中以 $M=\max(1,N_{\rm soft})$ 防止除零，报告中的 $M$ 仅用于软约束归一化，硬约束违反的代价单列为 10。隐藏测试的逐题用时和布局均未取得，两个含时情景只能用于比较时间假设对同一组公开结果的影响。

### 如何阅读第 4.5 节

表 4 只展示预先选定的第 0、49、99 题。官方 B* 树模拟退火与 v160 各独立实测一次，代价都固定 $T=1$，时间单列。决赛前三名的分数与时间来自[官方 Presentation](https://docs.google.com/presentation/d/1bCZjtqhRrpI9rVWQosctad_-6BBl6i9E/edit) 的获奖页，对应 PDF 第 17–19 页，按[官网获奖名单](https://www.iccad-contest.org/2026/Winners.html)核对队伍。冠军台湾大学（NTU）得分最低，亚军元智大学在前三名中总时间最短，第三名为阳明交通大学（NYCU）。获奖队使用 100 道隐藏题，成绩已经计入逐题相对用时。两组分数不能直接用于排位。

[官方模板](../../iccad2026contest/optimizer_template.py)的独立测试沿用主实验的样例顺序、线程和种子，保留不可行布局。计分参照 $L_0,A_0$ 来自每题的参考指标。若没有任何违反且用时等于该题中位数，达到两项参考指标即可得 1 分。这是公式的参照点，模板实际表现见[逐题记录](../model_test/report_a100/evidence/bstar.json)和[复测说明](../model_test/report_a100/README.md)。

保持 300 次 v160 的布局与用时不变，仅调整 Alpha 逐题时间中位数的倍率。主情景倍率为 $25.17/96.4282608$，另取[既有时间分析脚本](../model_test/timing_reference/score_scenarios.py)的严格情景 $0.20$，逐题重算后加权。两组估算分别为 0.741502 和 0.751843。后者有 241 次触及时间因子下限，前者有 273 次。若全部 300 次都触及下限，固定布局的估算代价下限为 $0.7\times1.05474591\approx0.738322$，从主情景还能降低约 0.00318。

## 文件介绍

### 中文版

| 文件 | 内容 |
|---|---|
| [output/pdf/FloorSet-zh.pdf](output/pdf/FloorSet-zh.pdf) | **当前中文版**，含赛题与计分、实现与三组实验、第 4.5 节算法基线及决赛比较 |
| `output/pdf/FloorSet-zh-v2.pdf` | 上一版中文报告，保留供对照，尚无第 4.5 节 |
| `output/FloorSet-zh-LaTeX.zip` | 可直接上传 Overleaf 的中文源码包，已包含参考文献库 |
| [zh/main.tex](zh/main.tex) | 中文编译入口，含项目目标、赛题要求、计分示例、训练及求解过程 |
| [zh/evaluation.tex](zh/evaluation.tex) | 实验设计、第 57 题计分示例、含时估算、官方基线与决赛比较、总结和复现入口 |
| [zh/pipeline.tex](zh/pipeline.tex) | 布局求解流程图 |
| [zh/exchange.tex](zh/exchange.tex) | 第 57 题模块交换前后的局部图 |
| [zh/timing.tex](zh/timing.tex) | 五个规模区间的阶段耗时与计分权重 |
| [zh/main-table.tex](zh/main-table.tex) | 官方公开验证集的三种配置对照 |
| [zh/paired-table.tex](zh/paired-table.tex) | 从合法化到同一父布局配对回放的结果 |
| [references.bib](references.bib) | 两版共用的英文原始文献条目 |

### 英文版与共用资料

| 文件 | 内容 |
|---|---|
| [output/pdf/FloorSet.pdf](output/pdf/FloorSet.pdf) | 双栏报告，包含源代码链接、实验图表与参考资料 |
| [.gitignore](.gitignore) | 忽略 LaTeX 编译缓存和本地预览 |
| `output/FloorSet-LaTeX.zip` | 本地打包的 LaTeX 源码，包含所有编译所需的 tex 和 bib 文件 |
| [main.tex](main.tex) | 课程任务、团队工作、计分规则与实现过程，文档编译入口 |
| [outcome.tex](outcome.tex) | 首页的最终验收结果 |
| [pipeline.tex](pipeline.tex) | 从输入图到输出矩形的示意图 |
| [evaluation.tex](evaluation.tex) | 测试设计、第 57 题计分示例、含时估算、官方基线与决赛比较、课程总结和复现入口 |
| [exchange.tex](exchange.tex) | 诊断第一轮第 57 题的同尺度局部图，平移与裁剪后保留三位小数 |
| [figures.py](figures.py) | 从实测摘要生成结果表、配对表和分规模耗时图 |
| [main-table.tex](main-table.tex) | 独立完整运行的三轮得分、无违反数量与实际用时 |
| [paired-table.tex](paired-table.tex) | 合法化、精修、基础搜索与两种动作排序的逐阶段结果 |
| [timing.tex](timing.tex) | 各规模的阶段耗时和评分权重 |
| [references.bib](references.bib) | 参考资料，编译只列正文引用项 |
| [WRITING_PLAN.md](WRITING_PLAN.md) | 前期资料清单与写作计划，原有实测值属于早期批次 |
| [../model_test/report_a100/README.md](../model_test/report_a100/README.md) | 本次独立实验设计、原始证据索引和复算说明 |

## 复现与编译

从仓库根目录运行以下命令，复核全套实验和三题基线，再生成前两个数据表与耗时图。原有的 12 月 16 日发布数据只作历史参照。课程报告主表使用 12 月 20 日的独立复测。

```sh
python project/model_test/report_a100/summarize.py
python project/model_test/report_a100/bstar.py
python project/report/figures.py
```

英文版在 `project/report/` 下编译，中文版在 `project/report/zh/` 下编译。两版均使用 TeX Live 的 ACM 模板、TikZ 和 Fandol 中文字体，中文版还使用 xeCJK。中文版与英文版共用同一批实测结果，图表标签分别维护。上面的图表生成脚本只更新英文版。

编译已有源码不需要训练数据、Python 或 GPU。使用 Overleaf 时上传对应版本的源码压缩包，选择 XeLaTeX，入口为 `main.tex`。本地中文源码默认读取上一级的 `references.bib`，独立压缩包从同目录读取该文件。

```sh
xelatex -halt-on-error main.tex
bibtex main
xelatex -halt-on-error main.tex
xelatex -halt-on-error main.tex
```

编译输出为 `main.pdf`。两版的提交文件分别为 `output/pdf/FloorSet.pdf` 和 `output/pdf/FloorSet-zh.pdf`。页数包含图表和参考资料。课堂展示幻灯片属于独立交付物。

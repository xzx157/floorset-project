# FloorSet 项目报告资料与编写计划（前期归档）

课程项目的实际交付见[报告与文件说明](README.md)。以下内容保留早期资料检索和初步设想。正式报告按项目任务、团队分工、实现与验收组织，结果采用 12 月 20 日的[独立复测](../model_test/report_a100/README.md)。

**拟题**　Constraint-Aware SoC Floorplanning with a Relational Transformer and Budgeted Local Search

**研究问题**　怎样把面积、连线、预放置与组约束转化为一组合法矩形？当大部分要求已满足时，追加少量局部搜索还能改善多少布局质量，需要付出多少时间？

**写作主线**　以 v160 的一次完整 `solve` 串联全文。用一个同形组说明网络怎样共享形状，用一个局部贴边或分组违反说明搜索怎样改变矩形。用完整公开集实测回答系统表现，用对照实验区分“增加搜索”与“改进排序”。全文省略版本演进史。

## 1. 提交要求与代码入口

依据 *VLSI CAD Fall 2026 — Course Project Guide* 英文原文第 1–3 页，课题为第 2 项。第 1 页要求突出基于开源工具完成的自有贡献，评分会考虑每人工作量。第 2 页要求 ACM 会议双栏报告，最多 4 页，另交 PowerPoint 或 PDF 幻灯片及源码仓库链接，并进行期末展示。第 3 页列出 FloorSet 的三篇建议读物。

- **报告格式。** 建议英文，采用 [ACM SIG Proceedings 模板](https://www.overleaf.com/latex/templates/association-for-computing-machinery-acm-sig-proceedings-template/bmvfhcdnxfty) 的 `\documentclass[sigconf,nonacm]{acmart}` 和 `ACM-Reference-Format`。`nonacm` 用于课程报告，不生成虚构的会议信息。指南未单独规定语种或参考文献豁免，按标题、作者、图表、参考文献合计不超过 4 页规划。保留原字号、页边距与栏距。
- **代码入口。** 报告首页与幻灯片均给出 [GitHub 仓库](https://github.com/xzx157/floorset-project) 和 [项目入口](https://github.com/xzx157/floorset-project/tree/main/project)。课程指南默认评阅 `master`，仓库公开且默认分支为 `main`，应明确标注 `Branch: main, directory: project/`。无需修改默认分支。
- **可复现版本。** 使用 [v160 发布快照 992a37b](https://github.com/xzx157/floorset-project/tree/992a37b781728974d245b9457718aaacd8de6a82/project)、[复现指南](../GUIDE.md)、[权重清单](../ml/initial_placement/SELECTED.json) 与 [Transformer 权重下载](https://github.com/xzx157/floorset-project/releases/tag/v020-checkpoint)。动作模型随仓库发布。发布提交整理了文档，原始测试的源文件与权重指纹以[测试审计](../model_test/v159_v160_a100/a100/v160_20261216_matched/SOURCE_AUDIT.json)为准。
- **作者与工作量。** 署名、单位与贡献按实际分工核对。将数据、神经模型、几何求解、动作策略及实验复核分别归属到实际参与者。课程展示可以用一页说明具体分工。

## 2. 写作资料及使用范围

### 2.1 官方资料

| 资料 | 用在报告中的内容 |
|---|---|
| [ICCAD 2026 Problem C 官网](https://www.iccad-contest.org/2026/Problems.html) · [题面](https://drive.google.com/file/d/1gwb6eQo50tS9jITlo5b6Edg1oWYiHV5C/view) | 题面第 3–5 页定义任务、输入与硬条件，第 6–9 页定义质量、软违反和规模加权。用自己的符号写出目标，明确矩形外框由布局决定。 |
| [官方 Q&A](https://drive.google.com/file/d/1aWoA-xS7mGR_ycrD0yXgN3dvPuU7kDRM/view) | Q16 说明训练标签的几何字段顺序，Q19 明确非负坐标，Q22 修订赛事环境，Q28 确认仅计 `solve`。区分实际复现实验环境与赛事环境。 |
| [IntelLabs/FloorSet](https://github.com/IntelLabs/FloorSet) · [竞赛目录](https://github.com/IntelLabs/FloorSet/tree/main/iccad2026contest) | 数据来源、公开验证集、官方接口。`fp_sol` 的宽高与坐标顺序不同于 `solve` 的返回顺序。官方模板的 B*-tree 模拟退火未处理全部约束，若引用需说明适用范围。 |
| [官方评测源码](../../iccad2026contest/iccad2026_evaluate.py) · [优化器模板](../../iccad2026contest/optimizer_template.py) | 核对硬可行性、归一化违反、参考差距截断、逐题计时和总分。以实测仓库里保留的评测器作为数值复算依据。 |
| [Alpha 逐题中位数](https://drive.google.com/file/d/1bo0VBOLZ0yrW8OIKv3vT6gaf3bIb_aZD/view) · [Alpha 前五名](https://drive.google.com/file/d/1hwEo9sdY3OsBE3KDHEzCHmew5wRCXhXJ/view) · [官方总结幻灯片](https://docs.google.com/presentation/d/1bCZjtqhRrpI9rVWQosctad_-6BBl6i9E/edit) | 只用于时间敏感性分析。幻灯片 PDF 第 17–19 页为隐藏集前三名。主情景用两个已公布子集中最短总时间之比 `25.17 / 96.4282608` 缩放逐题 Alpha 分母。这一假设不能推出真实决赛中位时间或排名。 |

### 2.2 自有实现与实验证据

| 需要解释的内容 | 直接依据 |
|---|---|
| 从输入约束到矩形 | [输入](../ml/initial_placement/experiments/versions/v020_refined_reference/input.py) · [关系 Transformer](../ml/initial_placement/experiments/versions/v020_refined_reference/model.py) · [解码](../ml/initial_placement/experiments/versions/v020_refined_reference/output.py) · [训练损失](../ml/initial_placement/experiments/versions/v020_refined_reference/loss.py) |
| 合法化与质量保护 | [起点和条件放松](../ml/initial_placement/experiments/versions/v142_single_quality17/legalize.py) · [稀疏锥投影](../ml/initial_placement/experiments/versions/v158_sparse_projection/projection.py) · [边距罚项](../ml/initial_placement/experiments/versions/v159_boundary_slack/my_optimizer.py) · [求解配置](../ml/initial_placement/experiments/versions/v159_boundary_slack/CONFIG.json) |
| v160 如何执行局部搜索 | [统一入口](../ml/initial_placement/experiments/versions/v160_ecbl_room_q/my_optimizer.py) · [房间动作](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/rooms.py) · [线性 Q 函数](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/policy.py) · [验收与回退](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/search.py) |
| 数据与训练 | [数据划分](../docs/DATA_PROTOCOL.md) · [训练说明](../docs/TRANSFORMER_TRAINING.md) · [数据审计](../docs/evidence/DATA_AUDIT.json) · [检查点复核](../docs/evidence/CLEAN_SELECTION.json) · [动作策略内部复核](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/TRAINING.json) |
| 公开集与配对消融 | [v160 三轮结果](../model_test/v160.json) · [同批逐题 CSV](../model_test/v159_v160_a100/a100/v160_20261216_matched/per_case.csv) · [同批聚合](../model_test/v159_v160_a100/a100/v160_20261216_matched/comparison.json) · [时间项](../model_test/v159_v160_a100/a100/v160_20261216_matched/TIME_FACTORS.json) · [初始化](../model_test/v159_v160_a100/a100/v160_20261216_matched/initialization.json) |
| 可选传统对照 | [GroupFlow 加尺寸优化的公开 100 题记录](../traditional/experiments/versions/v003_groupflow_sizing/runs/v003_groupflow_sizing__my_optimizer__cases_all100__20261125_201715_906519_seed20261011/summary.json)。评测器和 200 个数据文件指纹与发布测试一致。此记录来自不同平台，只能作本地布局 Cost 的背景对照，不能推导同机加速或单个模块的因果收益。 |

以开题汇报核对原始问题定义、成员及预期基线。该汇报中的传统算法实验属于前期工作，成稿数字从最终实测记录提取。仓库 [FINAL_REPORT.md](../docs/FINAL_REPORT.md) 供理解设计，正式论文的关键陈述回查具体实现和原始统计。

### 2.3 论文与引用取舍

[references.bib](references.bib) 收录 12 项，含竞赛入口和 11 篇论文。推荐按下列顺序初选前 9 项，正文中有实际引用才列入文末。

| BibTeX 键 | 资料 | 作用 |
|---|---|---|
| `contest2026` | [ICCAD Problem C](https://www.iccad-contest.org/2026/Problems.html) | 任务、官方评测与数据入口 |
| `mallappa2024floorset` | [Mallappa 等，ICCAD 2024](https://doi.org/10.1145/3676536.3676814) | 合成数据集和约束来源。题目的具体规则以竞赛修订版为准。 |
| `amini2022generalizable` | [Amini 等，KDD 2022](https://doi.org/10.1145/3534678.3539220) | 课程推荐。对照 CBL 与超图嵌入，解释本项目为何直接预测几何并将房间表示留给局部搜索。 |
| `dong2002ecbl` | [Dong 等，JCST 2002](https://doi.org/10.1007/BF02960760) | ECBL 表示空白房间的来源。区分已有表示与项目的动作生成、验证和回退。 |
| `ying2021graphormer` | [Ying 等，NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f1c1592588411002af340cbaedd6fc33-Abstract.html) | 解释结构关系如何进入注意力偏置。项目使用针对连线与组约束构造的关系。 |
| `goulart2026clarabel` | [Goulart 与 Chen，2026](https://doi.org/10.1007/s12532-026-00320-7) | 引用锥规划求解器。约束建模和求解器实现分别署明。 |
| `ernst2005fqi` | [Ernst 等，JMLR 2005](https://www.jmlr.org/papers/v6/ernst05a.html) | 批量拟合 Q 的思想来源。本项目按探测次数拟合线性函数，论文的树模型不用于推理。 |
| `huang2026nearoptimal` | [Huang 等，ICCAD 2026](https://arxiv.org/abs/2610.34046) | 对照解析初始化、增广拉格朗日与二阶锥合法化，明确共享技术及不同初始化方式。 |
| `yeh2026trinity` | [Yeh 等，Trinity，2026 预印本](https://arxiv.org/abs/2610.04957) | 对照生成、精修、合法化的分阶段评估。只在统计方法一致时比较数值。 |
| `adya2003fixed` | [Adya 与 Markov，TVLSI 2003](https://doi.org/10.1109/TVLSI.2003.817546) | 课程推荐。固定外框背景，比赛不再把固定外框作为硬约束。 |
| `chan2005representation` | [Chan 等，ISPD 2005](https://doi.org/10.1145/1055137.1055164) | 课程推荐。讨论布局表示与搜索空间的关系，适合答辩。 |
| `vaswani2017attention` | [Vaswani 等，NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html) | 若正文展开注意力公式，补充 Transformer 基础引用。 |

## 3. 四页双栏结构

初稿建议约 2,100–2,400 个英文词，按实际排版取舍。用本机 `acmart` 与 `ACM-Reference-Format` 单独试排 9 项文献时，双栏高度约占可用版心的 28%。为换栏和浮动图表预留余量，按 0.35–0.40 页安排参考文献。

| 页 | 读者应得到的答案 | 拟写内容与图表 |
|---|---|---|
| 1 | 任务是什么，团队解决了什么？ | 标题、作者、约 100 词摘要、源码链接、引言与相关工作。给出矩形输入输出、四类硬约束与三类软约束。图 1 用一张流程图区分学习预测、几何处理与独立评测。 |
| 2 | 怎样把网络预测变成合法解？ | 关系注意力、兼容同形组共享宽高比、不可变几何、训练目标、连续松弛与锥投影。给出 `w=√A·exp(r/2)`、`h=√A·exp(−r/2)`，说明为什么面积在解码阶段即受控，以及何时放松接触与贴边。 |
| 3 | 局部搜索如何决策，如何验证？ | 基础房间交换后检查剩余违反。说明插入、交换、重划、最多 96 个候选与 12 次试探，首次通过即停。图 2 展示真实案例的局部变化。交代训练隔离、设备、评分与三轮计时，放主实验表。 |
| 4 | 哪些改进有证据，哪些仍不确定？ | 同预算规则与学习排序复核、规模权重分析、限制、简短结论及贡献说明。下部预留参考文献。时间基准敏感性与逐题表放仓库，避免挤占正文。 |

**图 1**　原始输入 → 关系 Transformer → 共享形状解码 → 合法化和几何精修 → 有条件的房间搜索 → 原编号矩形。另画虚线标出只在训练使用的目标，以及只在评分使用的参考值。网络前向一次，循环箭头只放在局部候选探测处。

**图 2**　优先查阅批次中 `test_id=57` 的同轮原坐标。78 个模块，三轮分组违反均由 1 降至 0，局部展示前后接触关系。只有核对坐标后才能标出哪一块发生了移动。若没有可展示的原坐标，则用逐题 CSV 绘制按模块数排列的布局 Cost 差值图，标出零线及 101–120 模块区间。不得把示意图当成实测布局。

## 4. 拟采用的结果与论证

### 主表：官方公开验证集

原规模 21–120 个模块共 100 题，单张 A100 80GB PCIe，2 个 CPU 计算线程，三个新进程分别完整测量，固定种子 `20261011`。这是重复测量，不是三个独立训练种子。对照保留基础 ECBL 交换，关闭追加的 Q 动作试探。按同一批次和测试编号配对。

| 配置 | 硬合法 | 布局 Cost，T=1 | 100 题 solve 均值 ± 样本标准差 | 三轮贴边 / 分组 / 同形违反总数 |
|---|---:|---:|---:|---:|
| 不追加 Q 动作试探 | 300/300 | 1.056334 | 15.908 ± 0.117 秒 | 82 / 72 / 0 |
| 完整 v160 | 300/300 | 1.055323 | 16.003 ± 0.149 秒 | 69 / 60 / 0 |

- **可行性与成本。** v160 均通过非负坐标和原坐标重评分检查。每轮 76 题三类软违反均为零。已有缓存时构造平均另计 4.693 秒。完整求解时间包含推理、合法化和搜索。
- **局部收益。** 两配置累计贴边与分组违反从 154 次降到 129 次，下降 16.23%。布局 Cost 降低约 0.096%，平均用时增加 0.094 秒，差异小于各自轮间标准差。按逐题三轮均值和 `10⁻⁶` 容差，10 题改善、90 题持平。该计数是最终输出比较，不能当作动作接受次数。
- **为何总分变化小。** 第 i 题权重与 `exp(Nᵢ/12)` 成正比。最大 20 题占总权重约 81.13%，其布局 Cost 在两配置的三轮配对中均相同。因此数量较多的小规模改善对加权总分影响有限。
- **时间情景。** 主结果用本地布局 Cost 和实测秒数。若篇幅允许，另列假定分母下的含时估计 0.739213 与时间因子加权均值 0.700413。先逐题计算再聚合。不得与决赛隐藏榜单直接比较。
- **内部对照。** [内部复核](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/TRAINING.json)中独立 125 题采用同一初值，28 题触发搜索。无追加动作、同预算规则排序、学习排序的布局 Cost 分别为 1.197710、1.193546、1.195367。该结果支持局部动作的价值，尚不足以证明学习排序占优。内部集与公开集分开统计。
- **泛化边界。** 主网络训练 56,000 例。排除 448 个共享参考几何后，内部验证为 10,752 例。动作学习使用 432 个内部训练初值。公开验证没有进入梯度或策略拟合，但长期方案选择使用过公开反馈。隐藏集表现未知。

## 5. 写作顺序与验收

1. 固定数据源、版本和引用键，先做主表与图 2。确保主表可从 `comparison.json` 和 `per_case.csv` 重算，避免先定结论再选案例。
2. 写方法与图 1。突出约束编码、共享形状、稀疏合法化和局部验收如何协同。把比赛提供的输入、评测器、已有算法思想与团队实现逐项分开。
3. 写实验、局限和结论，再压缩相关工作、引言和摘要。若有补实验预算，最高优先级是固定相同初值、候选集合和最多 12 次的预算，对照规则与学习排序，并记录探测次数与实际耗时。不据公开结果重新选权重。
4. 按 ACM 双栏编译。检查总页数、图中文字、图表跨栏位置、文献与链接、未定义引用及溢出。超页时先精简背景与参数表，保留方法、主表和限制说明。提交前检查 PDF 中的源码链接、分支、固定快照和模型下载位置。
5. 最终交付为报告 PDF、独立的 PowerPoint 或 PDF 幻灯片、源码链接。保留 LaTeX 源文件、图表源数据及 BibTeX 文件供复现。当前材料只完成资料整理与写作设计。

# The FloorSet Challenge 课程项目报告

本报告面向 VLSI CAD 课程。中英文两版均采用 ACM 会议双栏模板，保留中文署名。首页给出[源代码仓库](https://github.com/xzx157/floorset-project)、[实验数据与复算入口](https://github.com/xzx157/floorset-project/tree/a0d4d1d15105d64e199789e1908084b31b836a0c/project/model_test/report_a100) 和[固定的求解器快照](https://github.com/xzx157/floorset-project/tree/992a37b781728974d245b9457718aaacd8de6a82/project)。徐子翔负责 Transformer、训练、合法化与验收。郦查德负责几何投影、局部搜索与动作排序。

**课程提交版 v8**　[中英文 PDF、LaTeX 源码与复算包](output/FloorSet-v8-Final.zip) · [中文 PDF](output/pdf/FloorSet-zh-v8-roles.pdf) · [English PDF](output/pdf/FloorSet-v8.pdf) · [中文源码](zh/main.tex) · [English source](main.tex)

两版均为 ACM 双栏四页，含图表与参考文献。第 1 页从项目目标、评分讲到约束转图，页底的图 1 横跨两栏，展示完整求解流程。第 2 页左栏讲解 Transformer 的输入输出、损失函数和推理加速，右栏介绍几何合法化与计算加速，并从固定尺寸的位置精修讲起。第 3 页左栏继续介绍联合精修、接触修复、验收回退，再讲解 ECBL 局部搜索、拟合 Q 迭代与输出，右栏给出初值与排序实验，并介绍独立消融的设置。第 4 页给出消融结果与分析、计时和计分、官方基线、决赛成绩对照、项目总结与参考文献。其他 PDF 留作历史对照。六页版对应的源码保存在提交 `74af7e3`。

**成绩批次**　[12 月 16 日发布记录](../model_test/README.md)的三轮均值为 1.055323、16.003 秒、缩放估分 0.739213。本报告使用 [12 月 20 日复测](../model_test/report_a100/README.md)的 1.054746、18.251 秒、缩放估分 0.741502。两次均使用同一入口和权重，墙钟预算可能改变精修路径。可在仓库根目录或解压后的 `report01/` 目录运行 `python -B project/model_test/report_a100/verify_report.py`，核对主要结果。

**方法来源**　[Amini 等（KDD 2022）](https://doi.org/10.1145/3534678.3539220)让策略选择角块列表中的模块与位置。本项目在连续空间先预测矩形，把连线与分组关系引入注意力，联合处理共享形状和接触树，再对遗留的软违反做有限步动作排序。ECBL、Clarabel 和拟合 Q 迭代分别引用已有的表示、求解器和学习算法。

## 第 3 节与实现文件

从 [v160 入口](../ml/initial_placement/experiments/versions/v160_ecbl_room_q/my_optimizer.py)和[调用顺序](../ml/initial_placement/experiments/versions/v160_ecbl_room_q/DESIGN.md)可以看到两个阶段的分工。第一阶段把题目输入转换为可行布局。第二阶段先做几何精修，再在精修后的布局上试探局部动作，用单独训练的线性 Q 模型排序，并对选中的动作做几何与代价检查。

| 小节 | 实现过程 | 对应文件 |
|---|---|---|
| 3.1 输入关系图 | 从官方 `solve` 的七项输入构建关系图，用约束行和重复连线示例说明节点特征、组关系和边权归一化 | [官方接口](../../iccad2026contest/iccad2026_evaluate.py)、[图构建入口](../ml/layout_refinement/experiments/versions/v052_legalize_topology_geometry_ab/pipeline.py)、[input.py](../ml/initial_placement/experiments/versions/v020_refined_reference/input.py) |
| 3.2 Transformer | 图张量与注意力、四路输出、监督与几何损失公式、四步位移目标、训练配置和批量推理 | [model.py](../ml/initial_placement/experiments/versions/v020_refined_reference/model.py)、[output.py](../ml/initial_placement/experiments/versions/v020_refined_reference/output.py)、[loss.py](../ml/initial_placement/experiments/versions/v020_refined_reference/loss.py)、[训练记录](../docs/TRANSFORMER_TRAINING.md) |
| 3.3 几何合法化 | 连续优化、接触树、分离和面积约束、稀疏锥投影、冲突处理、计算加速和按需重试 | [continuous.py](../ml/initial_placement/experiments/versions/v059_compiled_pipeline/continuous.py)、[projection.py](../ml/initial_placement/experiments/versions/v158_sparse_projection/projection.py)、[energy.py](../ml/initial_placement/experiments/versions/v157_lean_legalization/energy.py)、[legalize.py](../ml/initial_placement/experiments/versions/v142_single_quality17/legalize.py) |
| 3.4 几何精修 | 位置二次规划、联合调整尺寸与位置、沿轴平移、修复接触组、验收与回退 | [位置精修触发条件](../ml/initial_placement/experiments/versions/v158_sparse_projection/my_optimizer.py)、[position.py](../ml/initial_placement/experiments/versions/v053_compiled_contacts/position.py)、[联合精修](../ml/initial_placement/experiments/versions/v048_exact_geometry/geometry.py)、[sweep.py](../ml/initial_placement/experiments/versions/v048_exact_geometry/sweep.py)、[repair.py](../ml/initial_placement/experiments/versions/v049_timed_contact_repair/repair.py)、[执行与回退](../ml/initial_placement/experiments/versions/v125_skip_zero_work/geometry.py) |
| 3.5 ECBL 局部搜索与强化学习 | 空白分区、角块插入与墙坐标、候选动作、状态与奖励、Q 值拟合、推理与验收 | [ecbl.py](../ml/layout_refinement/experiments/versions/v003_topology_ppo/ecbl.py)、[slots.py](../ml/initial_placement/experiments/versions/v050_ecbl_slot_search/slots.py)、[基础搜索](../ml/initial_placement/experiments/versions/v050_ecbl_slot_search/search.py)、[rooms.py](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/rooms.py)、[policy.py](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/policy.py)、[train.py](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/train.py)、[动作验收](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/search.py) |
| 3.6 输出布局 | 沿用模块编号，以原始尺度返回左下角坐标、宽和高。每个模块对应一个四元组 | [求解入口的装配](../ml/initial_placement/experiments/versions/v059_compiled_pipeline/runtime.py)、[返回矩形列表的 solve](../ml/initial_placement/experiments/versions/v050_ecbl_slot_search/my_optimizer.py) |

### 第 2 页公式与求解路径

- **预测与修复。** [输出解码](../ml/initial_placement/experiments/versions/v020_refined_reference/output.py)用面积和对数宽高比恢复矩形。[损失函数](../ml/initial_placement/experiments/versions/v020_refined_reference/loss.py)中的 `relaxed_positions` 生成四步位移目标。该目标停止梯度，几何合法化器单独运行。
- **方向与接触。** [投影函数](../ml/initial_placement/experiments/versions/v158_sparse_projection/projection.py)传入方向分数时启用了 `alternative=True`。[分离方向选择](../ml/initial_placement/experiments/versions/v020_refined_reference/kernels.py)在该分支依据几何间距与当前贴边限制确定相对位置。方向头在训练中提供辅助监督。[接触树](../ml/initial_placement/experiments/versions/v053_compiled_contacts/kernels.py)则显式使用接触分数计算边权。
- **加速与恢复。** [直接调用 L-BFGS-B](../ml/initial_placement/experiments/versions/v126_direct_lbfgsb/driver.py)减少迭代时的包装开销。[分离图约简](../ml/initial_placement/experiments/versions/v052_compiled_geometry/kernels.py)用位集查找可以省去的不等式。放松贴边时，[边距惩罚](../ml/initial_placement/experiments/versions/v159_boundary_slack/my_optimizer.py)给投影目标加入线性项。[求解配置](../ml/initial_placement/experiments/versions/v159_boundary_slack/CONFIG.json)记录各轮迭代上限、精修预算和重试阈值。

**代理目标**　真实参考值仅供评分使用。[校准参数](../ml/initial_placement/experiments/versions/v020_refined_reference/PROXY_CALIBRATION.json)来自 200 个训练布局。合法化按线权和、面积平方根与线距系数的乘积估计参考线长。[候选打分](../ml/initial_placement/experiments/versions/v020_refined_reference/kernels.py)的面积分母是目标面积总和，连续优化另使用校准填充率。精修用[两组岭回归系数](../ml/initial_placement/experiments/versions/v020_refined_reference/proxy.py)从 16 个标准化特征预测线长和面积的归一化对数，再截断、取指数并恢复原尺度。

### 第 3.4 节的几何精修

图 1 将合法化与精修分别画出。合法化先保证矩形满足硬约束，精修继续减少线长、外框面积和软约束违反。精修不改变求解器权重，使用当前布局、题目输入和网络给出的矩形。各项时间预算来自[实际配置](../ml/initial_placement/experiments/versions/v159_boundary_slack/CONFIG.json)。

1. **位置精修**在仍有贴边或连通问题时触发。每个二次规划保持模块尺寸和预放置坐标，限制每轴移动范围，比较直接求解与沿接触树对齐的两个候选。未改善时，间隙惩罚从 2 降至 0.2，再降至 0，最多尝试四次。
2. **联合精修**同时优化位置、同形组共享尺寸和外框。[基准估计](../ml/initial_placement/experiments/versions/v020_refined_reference/proxy.py)根据网络初值和输入计算参考线长与面积，分别乘以 0.98 和 0.995 后代入报告的 $\hat C$。一次联合求解后，依次沿水平、竖直、水平、竖直方向平移可移动的模块或接触分量。扫描结果须通过硬约束检查，线长、面积和软违反总数均不能变差。
3. **接触修复**按所需位移排序未贴边目标与跨连通分量的模块对。先保证两块有正长度的切向交叠，再消除法向间隙。分离图正向和反向的最短路给出两侧能承担的位移范围。分别尝试可行区间的中点和两个端点。最多两轮、每轮 12 个目标，预算取 45 毫秒与此前求解时间的 3.5% 中较小者。
4. **质量验收与回退**使用[代价比上界](../ml/initial_placement/experiments/versions/v020_refined_reference/polish.py) $B$。联合精修先按 $\hat C$ 比较，再依次比较 $B$ 和归一化线长与面积之和。软违反总数不得上升。若 $B>1$，$\hat C$ 必须下降超过 0.0005。接触修复每轮须减少违反总数，并相对进入修复时的布局核算时间开销。未通过时保留修复前的布局。精修末尾若硬约束检查失败，整个阶段退回原合法布局。

[表 2 的配对记录](../model_test/report_a100/evidence/paired.csv)中，几何精修将本地代价从 1.179017 降至 1.056345，下降 10.40%。分组违反从 378 降至 72，下降 80.95%，贴边违反从 78 增至 81。精修阶段的降幅占合法化到 Q 排序结束总降幅的 $(1.179017-1.056345)/(1.179017-1.055002)\approx98.9\%$。这是同一条求解路径的分段统计，不能据此推断单独删除精修的效果。同步诊断中每轮精修约 5.62 秒，占诊断总用时 17.25 秒的 32.6%。

### 第 3.5 节的局部搜索

1. [ECBL 编码](../ml/layout_refinement/experiments/versions/v003_topology_ppo/ecbl.py)按模块边界分区，用相邻网格行中跨度相同的空段构成空房间。依次删除右上角房间，反转记录即可得到房间、插入方向与覆盖数量三列。`ReferenceSlots.from_layout` 将真实模块的边界坐标传播到水平和竖直墙图。基础搜索没有改变矩形时，追加搜索复用原有墙图。
2. [动作构造与解码](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/rooms.py)为目标模块列出可贴合的外框边和组内邻边。每个候选指定目标模块、房间、轴、贴合侧、边坐标与邻居。先按距离、尺寸与约束风险保留至多 96 个。执行时再尝试插入空白、交换或切分，只有一小部分候选需要实际解码。
3. [训练记录](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/TRAINING.json)中发布模型为 `larger12`。432 个训练初值产生 77 组非空候选，5,388 次独立试放中 201 次通过，其中插入 160 次、交换 21 次、切分 20 次。训练时每个动作均在原父布局上实测，推理时最多试 12 次。
4. [动作价值拟合](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/policy.py)从剩余一次的 $Q_1$ 拟合至 $Q_{12}$。验收成功的即时奖励为 $100(1-B)$，失败为 $-0.01$。当失败后仍可试探时，后续价值取剩余动作的最大预测值，下界为剩余 $k-1$ 步全部失败的折扣回报，上界为训练集最大收益。折扣系数为 0.9，岭回归系数为 5，常数项不受惩罚。推理时删除失败动作会改变候选数量和其他动作的平均特征，因此需要重新打分。

**排序收益**　每个父布局最多试 12 次，Q 排序希望先试高回报动作。三轮按题平均后，仅第 53、57、86 题优于规则，其中第 86 题贡献加权差的 77.8%。独立完整求解时，本地代价低 0.037%，用时长 6.61%。三轮无法分离排序本身的耗时。内部验证的 125 题中规则略优，尚无稳定的泛化优势。

### 训练与运行记录

- **训练初始布局网络。** [train_transformer.py](../ml/initial_placement/train_transformer.py) 用 AdamW 更新参数，学习率预热后按余弦衰减，权重衰减为 0.01，梯度范数上限为 1。前三轮只拟合参考矩形，之后逐轮引入几何项。每次内部验证都固定几何损失权重为 1，以便跨轮比较。[第 10 轮权重](../ml/initial_placement/experiments/versions/v020_refined_reference/CHECKPOINT.md)的去重内部验证损失为 0.07112。该值只用于核查训练结果，官方本地代价需另行运行评测器计算。[数据使用记录](../docs/DATA_PROTOCOL.md)说明内部验证集如何去重。官方公开验证集未用于模型训练，早期方案选择曾参考公开结果。
- **训练动作排序模型。** 固定第一阶段，用训练分片的布局生成候选，逐个执行并记录验收结果。将每个动作的 24 维标准化特征、其绝对值、其余候选的特征均值、二者逐维乘积、可选动作数的对数和常数项拼成 98 维输入。[动作策略](../ml/layout_refinement/experiments/versions/v067_ecbl_room_q/DESIGN.md)为剩余 1 至 12 次试探分别拟合线性模型。失败后，只更新可选集合和排名，父布局保持不变。
- **控制求解开销。** [v160 的执行顺序](../ml/initial_placement/experiments/versions/v160_ecbl_room_q/DESIGN.md)将权重加载与内核预热放在构造阶段。对含 $n$ 个模块的设计，位置精修预算为 $0.004+0.0005n$ 秒，联合精修预算为 $0.0028n$ 秒。预算决定是否继续试探，实际用时受机器负载影响。追加搜索以[质量上界](../ml/initial_placement/experiments/versions/v020_refined_reference/polish.py)提前筛选候选，只有通过筛选才执行完整硬约束检查。

第 4 节的分阶段计时统计各模块的实际用时。没有逐项关闭上述优化进行计时，因此不能据此给单项优化分配加速比。

## 赛题与分数从哪里核对

第 2 节说明约束与评分。第 4.1、4.2 节分别讨论初值以及几何精修与动作排序。第 4.3 节对照八项单独改动及三种布局表示。第 4.4 节分析耗时，第 4.5 节比较三种时间情景下的代价，第 4.6 节对比官方算法基线和决赛前三名。表 1 至表 3 按官方本地口径计分，表 4 列出 Alpha、Beta 同编号与缩放时间情景下的软约束罚因子、布局质量、时间因子与含时代价。计分公式中的 $Q_{\mathrm{geo}}$ 表示布局质量，实验表中的“Q 排序”指第二阶段的动作价值模型。

| 要核对的内容 | 原始依据 |
|---|---|
| 任务、四项硬约束、三类软约束与数据划分 | [ICCAD 2026 题目页](https://www.iccad-contest.org/2026/Problems.html)中的 [Problem C 题面](https://drive.google.com/file/d/1gwb6eQo50tS9jITlo5b6Edg1oWYiHV5C/view)第 3–9 页和[比赛仓库说明](../../iccad2026contest/README.md) |
| 求解器可见的信息 | [优化器模板](../../iccad2026contest/optimizer_template.py)和[评测器的调用代码](../../iccad2026contest/iccad2026_evaluate.py#L852-L890)。训练标签 `fp_sol` 按宽、高、横坐标、纵坐标排列。返回值按横坐标、纵坐标、宽、高排列 |
| 可行性、违反计数、参考值与加权 | [检查与计分函数](../../iccad2026contest/iccad2026_evaluate.py#L153-L608)、[参考值提取](../../iccad2026contest/iccad2026_evaluate.py#L808-L835)和[本地计时处理](../../iccad2026contest/iccad2026_evaluate.py#L925-L945) |
| 计时范围与比赛运行要求 | [官方问答](https://drive.google.com/file/d/1aWoA-xS7mGR_ycrD0yXgN3dvPuU7kDRM/view)第 3、5、6、13–16、19、22、28 问和[提交指南](https://drive.google.com/file/d/1OiKhswOKrlLNStzUHt1IDN6Ej2kXXJNW/view)。比赛机器的 CUDA 版本按第 22 问更正为 13.0。报告第 4 节另列课程复测环境 |
| 时间参照 | [逐题 Alpha 中位数](../docs/official/alpha_median_runtimes.csv)、[Beta 时间表](../model_test/report_a100/evidence/beta_medians.csv)、[Alpha 前五名](https://drive.google.com/file/d/1hwEo9sdY3OsBE3KDHEzCHmew5wRCXhXJ/view)、[官方结果幻灯片](https://docs.google.com/presentation/d/1bCZjtqhRrpI9rVWQosctad_-6BBl6i9E/edit)第 17–19 页、[情景计算脚本](../model_test/timing_reference/score_scenarios.py) |

### 如何阅读第 4.3 节

表 3 的各项改动单独运行，增量均相对于同一模型在合法化后的本地代价 1.179017。正值表示改动使代价升高。升、降、平按 100 道题逐题统计。屏蔽组与成员关系后，最大 20 题贡献的加权增量为 0.03151，约占总增量 0.03323 的 95%。布局表示的比较取自表 2 的 300 个父布局，保持相同的排序、试探上限和验收逻辑。详见[实验方法与局限](../model_test/report_a100/README.md)、[逐题代价和动作数](../model_test/report_a100/evidence/modules.csv)及[复算脚本](../model_test/report_a100/module_scores.py)。

v160 已在引入竖切消融前冻结。基础交换与追加搜索共享同一套 ECBL 房间，可以复用未改变的父布局分区。竖切空白在规则下仅第 74 和 86 题更好，另 98 题持平。未实测竖切与 Q 的组合。

### 表 4 的三种时间情景

表 4 使用同一批 A100 实测记录，布局和求解时间 $t$ 均固定，只有逐题参考中位用时 $m$ 不同。本批参考时间均大于 0.01 秒，按第 2 节公式可写成 $T=\max\{0.7,(t/m)^{0.3}\}$。表 1 的本地代价固定 $T=1$，不参与这三种含时估算。

| 时间基准 | 软约束罚因子 P | 质量 Q_geo | 时间因子 T | Cost ↓ |
|---|---:|---:|---:|---:|
| Alpha 基准 | 1.015193 | 1.038588 | 0.700000 | 0.738322 |
| Beta 同编号 | 1.015193 | 1.038588 | 0.700003 | 0.738325 |
| 缩放时间 | 1.015193 | 1.038588 | 0.702725 | 0.741502 |

- **Alpha 基准**采用[官方公布的逐题中位用时](../docs/official/alpha_median_runtimes.csv)，便于复算已知基准下的表现。
- **Beta 同编号**借用[官方 Beta 逐题中位数](https://drive.google.com/file/d/1NqbQLFai8jJ_l17AMDvEUdNmI1NJ7tpQ/view)，按编号 0–99 对齐。297 次达到下限。[官方说明](https://drive.google.com/file/d/19BvzEwQ_6yZMEiQ7SaUfJht5MqP16PH6/view)确认 Beta 使用另外的隐藏设计，因此该行只反映分母变化的影响。
- **缩放时间**用于考察对手提速后的表现。决赛逐题中位用时未知。决赛前三名中的最短总用时为 25.17 秒，Alpha 前五名中为 96.4282608 秒。假设每题的参考时间均缩至 Alpha 的 $25.17/96.4282608\approx26.1\%$，实际求解时间保持不变。该比值只取自两个公布子集的最快总用时，无法验证各题中位数是否同比变化。

首轮第 1 题用时 0.364661 秒，参考中位用时从 1.629 秒缩至 0.425207 秒。用时比从 0.2239 升至 0.8576，时间因子从 0.7000 升至 0.9550。第 57 题在两种基准下都达到了时间因子下限。

### 第 57 题复算

按从零开始的编号取 `test_id=57`，对应 78 个模块。以下补充例子区分诊断回放和正式计时，正文第 4.5 节只列第 1 题。

1. [配对诊断记录](../model_test/report_a100/evidence/paired.csv)的 `repeat=1` 记录了修复前后的状态。输入中有 25 个贴边要求，接触组和同形组的最大违反数分别为 12 和 3，故 $M=40$。父布局有一个接触组违反，$P=\exp(2/40)$。修复后 $P=1$。几何位置也随动作改变，因此前后的 $Q$ 各自计算。
2. [完整计时记录](../model_test/report_a100/evidence/public.csv)的 `repeat=1, variant=v160` 给出线长正差距 0.0055350056、面积正差距 0 和零软违反。本地代价为 1.0027675028。该次完整求解用时 0.21731114 秒。按缩放情景，中位时间取 $4.943\times25.17/96.4282608\approx1.290237$ 秒。用时比为 $0.21731114/1.290237\approx0.1684$，其 0.3 次方约为 0.586，低于 0.7。取下限 $T=0.7$ 后，含时代价为 $1.0027675028\times0.7\approx0.701937$。两次运行分别用来解释几何修复和计时，诊断插桩的用时未混入表 1 或表 4。

每轮都先算各题代价，再以 $\exp(n/12)$ 为权重求加权平均，最后对三轮取均值。评测器对参考线长和面积的相对差距采用 $(x-x_0)/\max(x_0,10^{-6})$，报告按本批数据的正参考值写成等价形式。数值实现中以 $M=\max(1,N_{\rm soft})$ 防止除零，报告中的 $M$ 仅用于软约束归一化，硬约束违反的代价单列为 10。隐藏测试的逐题用时和布局均未取得，三种含时情景只能用于比较时间假设对同一组公开结果的影响。

用原始 Alpha 中位用时计算，v160 的 300 次求解均达到时间因子下限，含时估分为 0.738322。按上述比例缩放后，273 次仍达到下限，其余 27 次使估分升至 0.741502。规则排序用时更短，缩放后的估分为 0.740433。Cost 先逐题计算 $P_iQ_{\mathrm{geo},i}T_i$，再做规模加权和跨轮平均。直接将表 4 的三个因子均值相乘会得到不同的结果。详见[时间分析脚本](../model_test/timing_reference/score_scenarios.py)和[三轮测量记录](../model_test/report_a100/evidence/public.csv)。

### 如何阅读第 4.6 节

表 5 只展示预先选定的第 0、49、99 题。官方 B* 树模拟退火与 v160 各独立实测一次，代价都固定 $T=1$，时间单列。决赛前三名的分数与时间来自[官方 Presentation](https://docs.google.com/presentation/d/1bCZjtqhRrpI9rVWQosctad_-6BBl6i9E/edit) 的获奖页，对应 PDF 第 17–19 页，按[官网获奖名单](https://www.iccad-contest.org/2026/Winners.html)核对队伍。冠军台湾大学（NTU）得分最低，亚军元智大学在前三名中总时间最短，第三名为阳明交通大学（NYCU）。获奖队使用 100 道隐藏题，成绩已经计入逐题相对用时。表 6 将官方成绩与 v160 的公开验证估算放在一起。缩放估分低于三队公布的分数，但题集和计时基准不同，且早期方案选择参考过公开集，可能引入选择偏差。实际排名仍需官方评测确认。

[官方模板](../../iccad2026contest/optimizer_template.py)的独立测试沿用主实验的样例顺序、线程和种子，保留不可行布局。计分参照 $L_0,A_0$ 来自每题的参考指标。若没有任何违反且用时等于该题中位数，达到两项参考指标即可得 1 分。这是公式的参照点，模板实际表现见[逐题记录](../model_test/report_a100/evidence/bstar.json)和[复测说明](../model_test/report_a100/README.md)。

## 文件介绍

[output/FloorSet-v8-Final.zip](output/FloorSet-v8-Final.zip) 收录最终版 `zh/FloorSet-v8-zh.pdf` 和 `en/FloorSet-v8-en.pdf`。两份报告的源码分别位于 `zh/tex/` 和 `en/tex/`，各自包含 `main.tex`、图表与正文子文件和 `references.bib`，可独立编译。另附离线复算目录 `report01/`。`report01/README.md` 列明逐题数据、配置、校验脚本和官方模板的用途。

### 中文版

| 文件 | 内容 |
|---|---|
| [output/pdf/FloorSet-zh-expanded.pdf](output/pdf/FloorSet-zh-expanded.pdf) | 历史六页中文扩展版 |
| `output/FloorSet-zh-expanded-LaTeX.zip` | 中文扩展版的历史源码包 |
| [zh/compact.tex](zh/compact.tex) | 中文兼容入口，直接载入同目录的 `main.tex` |
| [output/pdf/FloorSet-zh-v3.pdf](output/pdf/FloorSet-zh-v3.pdf) | 早期四页中文版，含三组实验与基线对照 |
| [output/pdf/FloorSet-zh.pdf](output/pdf/FloorSet-zh.pdf) | 上一版四页中文报告，五个步骤集中在第 2 页 |
| [output/pdf/FloorSet-zh-v4.pdf](output/pdf/FloorSet-zh-v4.pdf) | 上一版中文报告，补充构图过程、损失公式、合法化与加速 |
| [output/pdf/FloorSet-zh-v5.pdf](output/pdf/FloorSet-zh-v5.pdf) | 历史四页中文版，展开 ECBL、动作生成和拟合 Q 迭代 |
| [output/pdf/FloorSet-zh-v6.pdf](output/pdf/FloorSet-zh-v6.pdf) | 历史四页中文版，图 1 位于首页底部，表 5 对照主情景估分与决赛前三名成绩 |
| [output/pdf/FloorSet-zh-v7.pdf](output/pdf/FloorSet-zh-v7.pdf) | 消融前的中文四页报告，v8 在此基础上补充实验 |
| [output/pdf/FloorSet-zh-v7-ablation.pdf](output/pdf/FloorSet-zh-v7-ablation.pdf) | 上一版四页报告，消融位于第 4.6 节 |
| [output/pdf/FloorSet-zh-v7-revised.pdf](output/pdf/FloorSet-zh-v7-revised.pdf) | 中文修订稿，保留重写项目总结前的版本 |
| [output/pdf/FloorSet-zh-v8.pdf](output/pdf/FloorSet-zh-v8.pdf) | 中文 v8 初稿，第 4.3 节详解消融与布局表示对照，表 3 列出逐项代价和升降题数 |
| [output/pdf/FloorSet-zh-v8-revised.pdf](output/pdf/FloorSet-zh-v8-revised.pdf) | 中文 v8 修订稿，第 5 节以接触组为例说明预测与验证的分工 |
| [output/pdf/FloorSet-zh-v8-scoring.pdf](output/pdf/FloorSet-zh-v8-scoring.pdf) | 中文 v8 计分示例版，第 5 节汇总本地代价、含时估分与预估排名 |
| [output/pdf/FloorSet-zh-v8-factors.pdf](output/pdf/FloorSet-zh-v8-factors.pdf) | 中文 v8 计分对照版，表 4 按两种时间基准对照 P、Q、T 和 Cost，以第 1 题和第 57 题解释时间因子的变化 |
| [output/pdf/FloorSet-zh-v8-roles.pdf](output/pdf/FloorSet-zh-v8-roles.pdf) | **当前中文四页报告 v8**，图 1 和第 3.4 节单列几何精修，第 4.2 节分析精修与局部搜索的收益 |
| `output/pdf/FloorSet-zh-v2.pdf` | 早期中文报告，尚无第 4.5 节 |
| `output/FloorSet-zh-v8-LaTeX.zip` | 中文 v8 源码包，含参考文献库，可直接上传 Overleaf |
| `output/FloorSet-zh-LaTeX.zip` | 中文源码包的无版本号副本 |
| [zh/main.tex](zh/main.tex) | 中文四页版入口，含项目目标、赛题要求、计分示例、训练及求解过程 |
| [zh/evaluation.tex](zh/evaluation.tex) | 测试设置、初值、几何精修与排序、独立消融、阶段计时、含时估算、基线与决赛对照、项目总结 |
| [zh/pipeline.tex](zh/pipeline.tex) | 包含几何精修的六步求解流程图 |
| [zh/exchange.tex](zh/exchange.tex) | 第 57 题模块交换前后的局部图 |
| [zh/timing.tex](zh/timing.tex) | 五个规模区间的阶段耗时与计分权重 |
| [zh/main-table.tex](zh/main-table.tex) | 官方公开验证集的三种配置对照 |
| [zh/paired-table.tex](zh/paired-table.tex) | 从合法化到同一父布局配对回放的结果 |
| [references.bib](references.bib) | 两版共用的英文原始文献条目 |

### 英文版与共用资料

| 文件 | 内容 |
|---|---|
| [output/pdf/FloorSet-expanded.pdf](output/pdf/FloorSet-expanded.pdf) | 历史六页英文扩展版 |
| `output/FloorSet-expanded-LaTeX.zip` | 英文扩展版的历史源码包 |
| [compact.tex](compact.tex) | 英文兼容入口，直接载入同目录的 `main.tex` |
| [output/pdf/FloorSet-v8.pdf](output/pdf/FloorSet-v8.pdf) | **当前英文四页报告 v8**，结构、计算示例及实验数据与中文版一致 |
| [output/pdf/FloorSet.pdf](output/pdf/FloorSet.pdf) | 英文四页报告的无版本号副本 |
| [.gitignore](.gitignore) | 忽略 LaTeX 编译缓存和本地预览 |
| `output/FloorSet-v8-LaTeX.zip` | 英文 v8 源码包，包含所有编译所需的 tex 和 bib 文件 |
| `output/FloorSet-LaTeX.zip` | 英文源码包的无版本号副本 |
| [main.tex](main.tex) | 英文四页版入口，包含课程任务、团队工作、计分规则与实现过程 |
| [outcome.tex](outcome.tex) | 第 5 节的本地分数与缩放情景对照 |
| [pipeline.tex](pipeline.tex) | 包含几何精修的六步求解流程图 |
| [evaluation.tex](evaluation.tex) | 测试设置、初值、几何精修与排序、独立消融、阶段计时、含时估算、基线与决赛对照、项目总结 |
| [exchange.tex](exchange.tex) | 诊断第一轮第 57 题的同尺度局部图，平移与裁剪后保留三位小数 |
| [figures.py](figures.py) | 从实测摘要生成结果表、配对表和分规模耗时图 |
| [main-table.tex](main-table.tex) | 独立完整运行的三轮得分、无违反数量与实际用时 |
| [paired-table.tex](paired-table.tex) | 合法化、精修、基础搜索与两种动作排序的逐阶段结果 |
| [timing.tex](timing.tex) | 各规模的阶段耗时和评分权重 |
| [references.bib](references.bib) | 参考资料，编译只列正文引用项 |
| [WRITING_PLAN.md](WRITING_PLAN.md) | 前期资料清单与写作计划，原有实测值属于早期批次 |
| [../model_test/report_a100/README.md](../model_test/report_a100/README.md) | 本次独立实验设计、原始证据索引和复算说明 |

## 复现与编译

从仓库根目录运行以下命令，复核全套实验、独立消融和三题基线，再生成前两个数据表与耗时图。原有的 12 月 16 日发布数据只作历史参照。课程报告主表使用 12 月 20 日的独立复测。

```sh
python project/model_test/report_a100/summarize.py
python project/model_test/report_a100/bstar.py
python project/model_test/report_a100/module_scores.py
python project/report/figures.py
```

英文版在 `project/report/` 下编译，中文版在 `project/report/zh/` 下编译。两版均使用 TeX Live 的 ACM 模板、TikZ 和 Fandol 中文字体，中文版还使用 xeCJK。中文版与英文版共用同一批实测结果，图表标签分别维护。上面的图表生成脚本只更新英文版。

编译已有源码无需训练数据或 GPU。使用 Overleaf 时，上传本地生成的 `output/FloorSet-zh-v8-LaTeX.zip` 或 `output/FloorSet-v8-LaTeX.zip`，选择 XeLaTeX 和 `main.tex`。中文版在本地默认读取上一级的 `references.bib`，独立压缩包从同目录读取该文件。

```sh
xelatex -halt-on-error main.tex
bibtex main
xelatex -halt-on-error main.tex
xelatex -halt-on-error main.tex
```

如日志出现 `Temporary extra page added`，再运行一次 XeLaTeX 以更新总页数和交叉引用。

两版的默认编译结果都是四页的 `main.pdf`。`compact.tex` 是供原有构建命令使用的兼容入口，载入相同的正文。

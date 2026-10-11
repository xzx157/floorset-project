# FloorSet 项目使用指南

本文面向初次接触项目的同学，说明如何从 GitHub 下载并部署、理解 `my_optimizer.py` 的输入输出，以及修改算法后如何验证和测试。

- 项目仓库：[xzx157/floorset-project](https://github.com/xzx157/floorset-project)，私有仓库。
- 默认分支：`project/baseline`。
- [LOG.md](LOG.md) 单独记录仓库操作、执行命令、检查与发布结果；本指南只维护当前使用方式。
- 当前版本与测试结果见 [experiments/INDEX.md](experiments/INDEX.md)；reports/ 仅保留早期历史记录。

## 1. 项目目标与当前基线

项目对应 ICCAD 2026 Problem C：The FloorSet Challenge。给定模块面积、连线、外部引脚和约束，算法需要输出每个矩形模块的位置与宽高，让布局紧凑、连线较短，并满足约束。

基线 `experiments/versions/v000_baseline/my_optimizer.py` 与官方 `optimizer_template.py` 逐字节一致，采用 B*-tree + 模拟退火，没有增加神经网络或约束修复。官方参考版本为 `aadddcc2238695eb21e6542b8a6cd9e9fe6b80fa`，保留 Apache-2.0 许可证。

公开验证集随仓库提供：100 个样例，每例 21～120 个模块，共 200 个 `.pth` 文件，展开后约 267 MB。部署 CPU 基线不需要完整训练集，也不需要 GPU。Hugging Face 上约 69 MB 的验证包是压缩大小。

第一次部署按第 6 节操作；准备修改算法时先看第 4 节。已保存 `v001_maxrects`（MaxRects）和新策略 [v002_groupflow](experiments/versions/v002_groupflow/DESIGN.md)（分组与连线驱动的扫描线放置）。新策略是独立实现的组合探索，未证明全球首创。基线未完整处理比赛约束，因此“流程通过”和“输出合法布局”需要分别判断。

## 2. 实际目录与阅读顺序


```text
floorset-project/
├─ .venv/                            本地 CPU 环境，不纳入 Git
├─ README.md / LICENSE               官方项目说明与许可证
├─ AGENTS.md                         后续工作持续遵守的测试与版本约定
├─ GUIDE.md / LOG.md                 当前指南 / 实际操作日志
├─ lite_dataset*.py / *Loader.py     官方数据读取与入口
├─ utils.py / cost.py / visualize.py 官方通用辅助代码
├─ LiteTensorDataTest/               100 个公开用例、200 个数据/标签文件
├─ data/ images/ inteltest_layouts/  官方资料，保留原样
├─ prime*.py                         官方 Prime 数据相关代码
├─ iccad2026contest/
│  ├─ README.md / requirements.txt   官方比赛说明与依赖
│  ├─ FloorplanningContest_ICCAD_2026_v10.pdf
│  ├─ iccad2026_evaluate.py          所有版本共用的官方评测器
│  ├─ optimizer_template.py         保留原样的官方模板
│  └─ training_example.py           官方训练示例，当前不运行
├─ scripts/
│  ├─ test_optimizer.py             统一验证、测试、诊断与保存结果入口
│  └─ experiment_store.py           校验所选版本，记录结果与生成索引
├─ experiments/
│  ├─ README.md / INDEX.md           版本使用说明 / 结果索引
│  └─ versions/
│     ├─ v000_baseline/             官方 B*-tree + 模拟退火
│     ├─ v001_maxrects/             MaxRects 非基线适配
│     └─ v002_groupflow/            分组小岛、连线引导与扫描线合法化
│        ├─ DESIGN.md               本版方案、来源与观察
│        ├─ my_optimizer.py         本版唯一算法文件
│        └─ runs/                   本版历次测试结果
├─ tests/test_experiment_store.py    版本与结果保留的工具回归测试
├─ docs/environment-windows-cpu.txt 已验证环境的依赖版本
└─ reports/                         早期历史报告及忽略的工具临时记录
```

建议阅读顺序：本文 → [`my_optimizer.py`](experiments/versions/v001_maxrects/my_optimizer.py) 中的 `MyOptimizer` → [`iccad2026contest/README.md`](iccad2026contest/README.md) → [`iccad2026_evaluate.py`](iccad2026contest/iccad2026_evaluate.py) 中的 `ContestEvaluator.evaluate()`。

前面讨论过的 `solver/initialization.py`、`solver/search.py`、`solver/repair.py`、`solver/checks.py`，以及 `train.py`、`model.py`、`checkpoints/` 都是后续扩展位置，**当前没有创建这些空文件**。保留未改动的官方基线，每个新方案在自己的版本目录中实现。

## 3. 代码结构分析图与调用关系

下面的图以 Mermaid 保存。支持 Mermaid 的 Markdown 查看器会直接显示图；不支持时可阅读节点文字及箭头，或在支持 Mermaid 的编辑器中预览本文。

### 图一：真实评测调用关系

```mermaid
flowchart TD
    A["启动 scripts/test_optimizer.py"] --> V["experiment_store.py 按算法路径校验现有版本"]
    V --> B["设置 CPU 线程数和随机种子"]
    B --> C["调用官方接口验证和评测函数"]
    C --> D["ContestEvaluator.evaluate()"]
    D --> E["litetestLoader.py 导出的验证 Dataset"]
    E --> F["lite_dataset_test.py 读取验证样例"]
    F --> G["逐个取得面积、连线、引脚、约束"]
    D --> H["动态加载 my_optimizer.py 并初始化 MyOptimizer"]
    H --> I["MyOptimizer.solve()：我们的算法入口"]
    G --> I
    I --> J["返回每个模块的 x、y、w、h"]
    J --> K["evaluate_solution() 检查合法性与质量"]
    F -. "参考布局与指标只供评测使用" .-> K
    K --> L["compute_cost() 计算单例成本"]
    L --> M["compute_total_score() 汇总加权分数"]
    M --> N["保存结果和布局 JSON，重评分并输出诊断"]
    N --> O["保存到同版本 runs，记录指纹并更新 INDEX.md"]
    style I fill:#fff0b3,stroke:#b8860b,stroke-width:3px
```

`test_optimizer.py` 配置线程与种子，直接调用官方验证、评测和重评分函数，并保存诊断。`_load_optimizer()` 通过文件路径导入求解器，并创建对象。评测器把每道题交给同一个求解器对象的 `solve()` 方法。黄色节点是未来主要修改的位置。

验证数据的参考答案会用于官方判分，但不会完整传入 `solve()`。输入中的 `target_positions` 仅提供固定尺寸、预放置模块必须遵守的信息，自由模块的对应项是 `-1`。不能把训练标签或验证答案偷偷传给算法。

### 图二：当前官方基线内部怎么工作

```mermaid
flowchart TD
    A["MyOptimizer.solve() 接收一例输入"] --> B["准备初始宽高：固定模块读已知尺寸，其余从等面积正方形开始"]
    B --> C["建立 BStarTree"]
    C --> D["tree.pack() 将树解码成矩形坐标"]
    D --> E["_cost() 计算线长与包围盒面积代价"]
    E --> F["随机旋转模块或在树中删除再插入"]
    F --> G["重新 pack 并计算代价差"]
    G --> H["模拟退火规则决定接受还是回退"]
    H --> I["记录当前找到的最好方案，并逐步降温"]
    I --> J{"温度仍高于结束温度？"}
    J -->|"是"| F
    J -->|"否"| K["返回 best_positions"]
```

- **B*-tree**：一种描述矩形相对位置的树。`pack()` 把树结构变成真正的坐标。
- **模拟退火 SA**：反复尝试修改；早期允许接受某些更差的方案，以增加探索；温度降低后，更倾向于保留改进。
- 当前初始温度 `100`、结束温度 `1`、降温率 `0.9`、每个温度尝试 `20` 次；均保留官方值。
- 当前 `_cost()` = 模块间 HPWL + 引脚到模块 HPWL + `0.01 × 包围盒面积`。HPWL 在这里用于衡量连线长度；包围盒是能罩住全部模块的最小轴对齐矩形。
- 模板定义了 `move_swap()`，但当前搜索循环实际选择的是旋转与删除再插入。

**基线能执行，不等于能满足全部比赛约束。** 模板未完整处理固定形状、预放置、MIB、分组和边界要求。本次按要求保留原样，测试会如实报告合法性，不把不合法布局伪装成成功算法。

### 图三：未来使用神经网络时的关系（当前未实现）

```mermaid
flowchart LR
    A["未来的 train.py"] --> B["官方 get_training_dataloader()"]
    B --> C["lite_dataset.py 按分片读取训练数据"]
    C --> D["未来的 model.py 计算预测与损失"]
    D --> E["更新模型参数并保存权重"]
    E --> F["MyOptimizer.__init__() 加载权重"]
    F --> G["solve() 使用预测，再修复与搜索"]
    G --> H["官方评测器判分"]
```

训练与推理是两个阶段。官方 `training_example.py` 只展示读取样例、计算可微损失和梯度，没有完整网络或可直接使用的训练好模型。当前基线测试不会实例化训练 Dataset，也不会下载百万样例。

## 4. my_optimizer.py 的输入输出分析与修改后的验证测试

算法位于 `experiments/versions/<版本>/my_optimizer.py`，例如 [MaxRects 版本](experiments/versions/v001_maxrects/my_optimizer.py)，入口类为 `MyOptimizer`。官方评测器导入这个类，创建对象，再逐个调用 `solve()`；它不是读取命令行文件并独立运行的脚本。

### 4.1 接口和张量形状

保留类名、`verbose` 构造参数及下面的 `solve()` 接口，便于官方框架加载：

```python
class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose: bool = False):
        super().__init__(verbose)
        # 一次性的参数设置或模型加载

    def solve(
        self,
        block_count: int,
        area_targets: torch.Tensor,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
        constraints: torch.Tensor,
        target_positions: torch.Tensor = None,
    ) -> List[Tuple[float, float, float, float]]:
        # 每个样例的布局计算
        ...
```

这段代码只展示接口，不应复制它覆盖完整求解器。`torch.Tensor` 是 PyTorch 的数值数组；形状 `[N, 5]` 表示 N 行、每行 5 个数字。

令 N 为模块数、E 为模块间连接条数、F 为引脚到模块连接条数、P 为外部引脚数：

| 参数 | 单例形状/类型 | 每个值的含义 | 使用时注意 |
|---|---|---|---|
| `block_count` | Python `int`，记为 N | 本例有效模块总数 | 返回结果必须恰好有 N 行 |
| `area_targets` | `[N]` 浮点张量 | 第 i 项是模块 i 的目标面积 | 对可变形模块约束 `w × h`，不是直接指定宽高 |
| `b2b_connectivity` | `[E, 3]` 浮点张量 | 每行为 `(模块 i, 模块 j, 权重)` | 前两列读取为整数索引，第三列为浮点权重 |
| `p2b_connectivity` | `[F, 3]` 浮点张量 | 每行为 `(引脚编号, 模块编号, 权重)` | 第一列是引脚，不是另一个模块 |
| `pins_pos` | `[P, 2]` 浮点张量 | 每行 `(引脚 x, 引脚 y)` | 引脚位置已给定，不属于需要摆放的矩形 |
| `constraints` | `[N, 5]` 浮点张量 | 五列见下一小节 | MIB/分组列是组号，不能全部当布尔值处理 |
| `target_positions` | `[N, 4]` 浮点张量或默认 `None` | 已公开的 `(x, y, w, h)` 信息 | `-1` 表示该项未提供；不是全部标准答案 |

以上是官方评测单例输入的形式。如果以后复用训练批次，可能有补齐用的 `-1`；应识别无效模块/连接，不把补齐项当真实数据。官方线长函数会跳过第一列为 `-1` 的连接。

实际读取公开样例得到的形状如下，方便与变量对应：

| 输入 | test ID 0，21 个模块 | test ID 99，120 个模块 |
|---|---|---|
| `area_targets` | `(21,)` | `(120,)` |
| `b2b_connectivity` | `(44, 3)` | `(7056, 3)` |
| `p2b_connectivity` | `(85, 3)` | `(3524, 3)` |
| `pins_pos` | `(68, 2)` | `(330, 2)` |
| `constraints` | `(21, 5)` | `(120, 5)` |

连接数量也影响计算量，模块数并不是运行时间的唯一决定因素。当前官方线长函数按矩形中心计算加权曼哈顿距离，例如两个中心相差 3 个横向单位和 4 个纵向单位，距离是 `3 + 4 = 7`，再乘连接权重。

### 4.2 constraints 和 target_positions 怎么一起读

`constraints[i]` 五列顺序固定：

| 列号 | 字段 | 解释 | 约束性质 |
|---|---|---|---|
| 0 | fixed | 非 0 表示固定形状 | 硬约束：宽高不变；可以寻找新的位置 |
| 1 | preplaced | 非 0 表示预放置 | 硬约束：位置和宽高都不变 |
| 2 | MIB 组号 | 同一正组号的模块要求尺寸一致，0 为无组 | 软约束 |
| 3 | cluster 组号 | 同一正组号的模块要求相邻并连成一组，0 为无组 | 软约束 |
| 4 | boundary 编码 | 要接触布局包围盒的哪条边/哪个角，0 为无要求 | 软约束 |

boundary 使用位掩码：左 `1`、右 `2`、上 `4`、下 `8`；组合值例如 `5=1+4` 为左上角，`10=2+8` 为右下角。边界指最终布局自身的包围盒边界，不是预先给定大小的画布。

`target_positions[i]` 的信息取决于模块种类：

```text
自由模块：    (-1, -1, -1, -1)   位置与形状由算法决定
固定形状：    (-1, -1,  w,  h)   宽高已知，位置由算法决定
预放置模块：  ( x,  y,  w,  h)   四个值均需保持
```

例如 `area_targets[i]=100` 的自由模块可以先设为 `w=10,h=10`，也可以采用 `w=20,h=5`。但如果固定形状给出 `w=20,h=5`，就不能随意改成 `10×10`，也不能直接旋转成 `5×20`。预放置模块还不能因压紧布局而改变 `(x,y)`。

### 4.3 输出、状态与评分边界

返回 Python 列表，列表第 i 项必须对应输入编号 i：

```python
positions = [
    (0.0, 0.0, 10.0, 10.0),   # 模块 0：左下角 (0,0)，宽 10，高 10
    (10.0, 0.0, 20.0, 5.0),   # 模块 1：左下角 (10,0)，宽 20，高 5
]
```

上例仅说明两模块输出格式，并不是验证集答案。返回要求包括：

1. 恰好 N 项，每项恰好 4 个数，顺序 `(x,y,w,h)`。
2. 数值有限，不能有 `NaN` 或无穷；宽、高为正。建议把张量标量转换为 Python 浮点数。
3. 模块不重叠，接触边缘允许；可变形模块面积与目标相差不超过 1%。
4. 固定形状保持指定宽高，预放置保持指定位置及宽高；官方代码的该项数值容差为 `1e-4`。
5. 训练标签 `fp_sol` 的顺序是 `(w,h,x,y)`，不是输出顺序，使用训练标签时必须转换。

同一个 `MyOptimizer` 对象会处理多道题。`__init__()` 适合放一次性的参数和模型加载；每个样例的位置、树、约束缓存应在 `solve()` 内初始化，不能把上一例的模块编号或布局误带入下一例。

主要修改位置：

| 位置 | 可以改什么 | 验证重点 |
|---|---|---|
| `__init__()` | 参数、模型加载、一次性预计算 | 保留 `verbose`，多例运行状态正常 |
| `solve()` | 初始化、约束保护、搜索、修复、选解 | 输出格式、硬约束、软约束、耗时 |
| `_cost()` | 搜索时使用的代理目标 | 最终用官方评测结果确认是否改进 |
| `BStarTree.pack()` / move 方法 | 解码与邻域操作 | 不丢模块、不重复模块、不破坏固定要求 |

官方 `iccad2026_evaluate.py`、`optimizer_template.py` 和数据保留为对照。不要把搜索用的 `_cost()` 与正式判分的 `compute_cost()` 混淆，也不要改评分公式来提高结果。

### 4.4 修改后的一键验证与测试

所有真实用例都使用 [`scripts/test_optimizer.py`](scripts/test_optimizer.py)。算法直接放在版本目录，通过 `--optimizer` 选择，脚本从父目录识别版本名；无需复制到比赛目录，也无需另外指定版本号。

从仓库根目录执行：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --optimizer experiments/versions/v002_groupflow/my_optimizer.py --case-ids 0 49 99 --require-feasible
```

**功能**：语法和数据完整性检查 → 官方虚拟样例接口验证 → 真实样例求解 → 核对模块数、四列有限数值及正宽高 → 保存坐标并调用官方函数重新评分 → 核对两次评分一致 → 输出硬约束和软约束诊断 → 保存结果、更新总索引。算法只得到官方允许的 solve 参数；标签由评测器用于判分。

常用的三组参数：

| 参数 | 功能 |
|---|---|
| `--optimizer experiments/versions/v002_groupflow/my_optimizer.py` | 必填，手动选择版本内的算法文件；换成 v000_baseline、v001_maxrects 或未来 v003 即切换方案 |
| `--case-ids 0 49` / `--all` | 选择不重复的用例 ID，范围 0～99；默认 0、49、99，对应 21、70、120 模块；全量与指定 ID 互斥 |
| `--snapshot` / `--no-snapshot` | 保留 / 不保留本次测试结果快照；默认保留，所以可省略 --snapshot |

例如：

```powershell
# 单个用例，默认将结果写入所选版本的 runs/
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --optimizer experiments/versions/v002_groupflow/my_optimizer.py --case-ids 0

# 同一个算法与用例，只看终端，结束后清理本次临时结果
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --optimizer experiments/versions/v002_groupflow/my_optimizer.py --case-ids 0 --no-snapshot

# 需要完整评估时才运行全部 100 例
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --optimizer experiments/versions/v002_groupflow/my_optimizer.py --all --require-feasible
```

其他可选参数：

| 参数 | 功能 |
|---|---|
| `--seed 20261011 --threads 2` | 固定种子和计算线程，默认即这两个值；算子间线程固定为 1，真实用例顺序运行 |
| `--note '测试目的'` | 为本次运行留下备注 |
| `--data-path 路径` | 指向包含 LiteTensorDataTest/ 的目录，默认仓库根目录 |
| `--require-feasible` | 流程完成后还要求所有布局合法；否则退出 2 |
| `--rebuild-index` | 仅重新生成 experiments/INDEX.md，不运行求解，无需 --optimizer |

**输入文件**：

| 文件 | 用途 |
|---|---|
| `experiments/versions/<版本>/my_optimizer.py` | 唯一算法代码，必须通过 --optimizer 指定；直接导入，不另存源码副本 |
| 同版本 `DESIGN.md` | 必须存在，记录本版原理、来源、参数和局限；运行配置保存其指纹 |
| `LiteTensorDataTest/config_21…config_120/litedata_1.pth` | 面积、连线、引脚和约束 |
| 同目录 `litelabel_1.pth` | 官方评测参考信息，以及允许传给算法的固定/预放置目标的来源 |
| `iccad2026contest/iccad2026_evaluate.py` 等共享官方代码 | 数据读取、接口验证、合法性检查和评分 |

脚本要求公开验证数据共 200 个 .pth 文件完整存在，不会自动下载完整训练集。当前环境使用 CPU，不需要 GPU。

**输出文件**：默认只有一个位置：`experiments/versions/<所选版本>/runs/<运行名>/`。运行名包含版本、算法、用例、时间和种子，例如 `v002_groupflow__my_optimizer__cases_0-49-99__20261011_174710_474157_seed20261011`。其中 `0-49-99` 表示三个 ID；全量记为 all100。每次运行建立新目录，不覆盖旧结果，也没有另一个原始输出目录。

| 文件 | 功能 |
|---|---|
| `config.json` | 参数、实际命令、版本、算法/设计/数据/共享评测器指纹及机器环境 |
| `summary.json` | 首先阅读：流程是否通过、布局是否合法、成本、求解耗时、阶段与失败原因 |
| `diagnostics.json` | 每个用例的重叠、面积、固定尺寸、预放置、MIB、分组及边界诊断 |
| `result.json` | 完整官方评测返回结果 |
| `solutions.json` | 按用例保存模块的 (x,y,w,h)，可用于画图或复查 |
| `rescore.json` | 对已保存坐标重新评分的结果，用于确认保存前后判分一致 |
| `run.log` | 终端输出和异常堆栈 |

前 3 个 JSON 随 Git 保存；完整结果、坐标、重评分及日志保留在同一目录的本地文件中，由 Git 忽略。失败运行可能只有配置、摘要、日志等已完成阶段的文件。

`--no-snapshot` 仍直接使用所选版本的算法，但只把本次结果和日志写到仓库内的临时目录，退出后清理，不新增 runs 记录或更新索引，不删除旧结果。异常与 Ctrl+C 也执行清理；强制终止进程或断电可能留下临时目录。

**结果判断**：退出 0 表示流程通过；退出 1 表示语法、接口、执行或评分一致性等检查失败；加 --require-feasible 时，流程通过但布局不合法退出 2。PowerShell 用 `$LASTEXITCODE` 查看。`pipeline_passed=true` 与 `all_feasible=false` 可以同时出现，不能把跑通等同于布局合法。

比较不同版本时使用相同用例顺序、种子、线程、机器和搜索预算。索引中的“对比组”还包含数据、共享官方代码、测试脚本和环境指纹；组相同的成功运行才适合直接比较。当前本地官方评分 RuntimeFactor 为 1，真实速度另看 runtime_seconds。实际操作记入 [LOG.md](LOG.md)。

### 4.5 建立与更新版本

每个版本只维护 `DESIGN.md`、`my_optimizer.py` 和 `runs/`。官方代码共用，不复制 source/；不建立 drafts/、manifest 或比赛目录下的算法副本。

例如从已存在的 v002_groupflow 建立尚不存在的 v003：

```powershell
New-Item -ItemType Directory -Path experiments/versions/v003 | Out-Null
Copy-Item experiments/versions/v002_groupflow/my_optimizer.py experiments/versions/v003/my_optimizer.py
Copy-Item experiments/versions/v002_groupflow/DESIGN.md experiments/versions/v003/DESIGN.md
```

直接修改新目录的 my_optimizer.py，在同目录 DESIGN.md 写清目标、原理、参数、变化、来源和局限，再执行：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --optimizer experiments/versions/v003/my_optimizer.py --case-ids 0 --require-feasible
```

结果自动进入 v003/runs/；以后给该版增加测试，仍使用完全相同的 --optimizer 路径，改变 --case-ids 即可。先打开 [INDEX.md](experiments/INDEX.md)，点击版本看方案，点击运行看摘要。

第一次保存测试后，算法指纹已记入 config.json。此后修改该版本代码会被拒绝，避免旧结果与新代码混在一起；继续改算法须建立下一版本。DESIGN.md 可以补充测试观察，每次记录它的指纹，不另存说明副本。仓库 [AGENTS.md](AGENTS.md) 也保存了这套后续工作约定。

## 5. 测试结果如何阅读与归档

“通过”应明确是哪一层：

| 层次 | 看什么 | 表示什么 |
|---|---|---|
| 程序能执行 | 导入、接口、退出码、JSON 的 `error` | 能接收输入、执行并返回结果 |
| 输出格式正确 | 长度、四列、有限数字、正宽高 | 框架可以读取布局 |
| 布局合法 | `is_feasible` 与硬约束诊断 | 满足不重叠、面积、固定/预放置要求 |
| 布局质量 | 线长、包围盒、软约束、成本与耗时 | 在合法性基础上比较性能 |

成本越低越好；不合法成本为 10，总分使用 `exp(n/12)` 加权，因此大规模样例更重要。分组、MIB 同尺寸、边界属于软约束，违反会增加惩罚。

**“评分参考”与“官方算法基线”是两件事。** 官方源码中的 baseline 一词容易混淆：

| 名称 | 来源 | 用途 |
|---|---|---|
| 评分参考指标 baseline_metrics | 数据集标签中的参考布局及已存线长/面积；由官方 `_extract_baseline()` 提取 | 计算每个预测布局的线长差距、面积差距，运行评测时就已有 |
| 算法基线 v000_baseline | 官方 optimizer_template.py 的未修改副本 | 实际运行后，与 v001/v002 比较求解表现；其结果不是上述归一化分母 |
| 算法内部 proxy | 各版根据输入设计的选解目标 | 帮助搜索，不能替代官方 cost 或 total_score |

因此，不先运行 v000 也能按官方方法给 v001/v002 评分；但没有 v000 的全量运行，就不能宣称已经完成“相对官方模板的完整实验对照”。参考指标只由评测器读取，不能把参考答案传给求解算法。

本地 RuntimeFactor=1 时，合法单例的官方成本为：

```text
H = (预测线长 - 参考线长) / max(参考线长, 1e-6)
A = (预测包围盒面积 - 参考面积) / max(参考面积, 1e-6)
V = 软约束违反数 / max(软约束最大可能违反数, 1)
cost = min((1 + 0.5 * (max(0,H) + max(0,A))) * exp(2*V), 9.999999)
任何硬约束违反 → cost = 10
total_score = sum(cost_i * exp(n_i/12)) / sum(exp(n_i/12))
```

其中软约束最大可能违反数 = 有边界要求的模块数 + 各分组的“成员数−1”之和 + 各 MIB 组的“成员数−1”之和。H、A 为负时按 0 计，因此优于参考指标的部分不会继续降低这一项成本；总成本也不是百分制准确率。

例如 v002 的用例 0：参考线长 4.224009275、参考面积 6955；预测线长 5.406571174、预测面积 9805.050929。得到 H=0.279961956、A=0.409784461、V=0.217391304，代入公式为 cost=2.077327784。这个计算没有使用 v000 的求解成绩。已对 v001/v002 全部 200 个单例成本及两个加权总分独立复算，均与官方返回值一致。

源码入口：[`_extract_baseline()`](iccad2026contest/iccad2026_evaluate.py#L806)、[`compute_cost()`](iccad2026contest/iccad2026_evaluate.py#L306)、[`compute_total_score()`](iccad2026contest/iccad2026_evaluate.py#L579)。

三版现已完成全部 100 个公开验证用例，所有保存布局的重评分均一致：

| 版本 | 合法数 | 官方加权总成本，越低越好 | 求解合计秒数 |
|---|---|---|---|
| v000 官方 B*-tree + 模拟退火模板 | 0/100 | 10.000000 | 1576.224 |
| v001 MaxRects | 100/100 | 9.122373 | 115.798 |
| v002 GroupFlow | 100/100 | 3.822786 | 78.670 |

三版对比组均为 `2b08d20aab6bd98db05c1ba7210d570024e96a7a33bbfe24e43e95fc0ebee70b`，用例、种子、线程、数据、共享程序、测试脚本及环境一致。各算法保持自己的原搜索预算；耗时为本机单次测量。已独立复算全部 300 个单例成本及三个总分。

v000 每例均触发固定尺寸/预放置硬约束检查，合计 574 个模块违反；没有重叠或自由模块面积违反。其 10 分全部为非法布局罚分，不能据此计算“合法布局质量提升百分比”。流程通过，但 `--require-feasible` 验收不通过，summary 的 exit_code 为 2。完整条件与结果见 [v000 全量说明](experiments/versions/v000_baseline/DESIGN.md#完整公开验证集测试2026-10-11)；早期三例结果保留为历史记录。

`diagnostics.json` 的 `fixed_violations`、`preplaced_violations` 是官方额外几何诊断，不能直接相加当成硬约束总数。合法性由 `overlap_violations`、`area_violations`、`dimension_violations` 三项共同决定，以 `is_feasible` 为准。

v001 到 v002 的全量成本降低 58.0944%，这一比较基于两版都合法的 100 个用例。逐项对比及面积取舍见 [v002 的完整测试说明](experiments/versions/v002_groupflow/DESIGN.md#完整公开验证集测试2026-10-11)。这些是公开验证集成绩；本地运行时间因子为 1，不能直接当作隐藏测试或正式比赛排名。

文档职责：

- `GUIDE.md`：当前如何部署、如何理解接口、如何测试。
- `LOG.md`：实际做了什么、执行了什么命令、结果和提交信息。
- `reports/` 中的摘要：早期历史条件与测量，日后不再在这里新增算法测试。
- `experiments/`：每版 DESIGN.md、my_optimizer.py 和 runs/；配置/摘要/诊断纳入 Git，完整结果与日志留在同一运行目录的本地文件中。
- `reports/smoke/`、`reports/manual/`：早期原始测试、迁移备份及工具验证记录，不纳入 Git。

官方 `--visualize --test-id N` 显示参考布局，不能当成算法预测图。要画自己的布局，应读取一键测试保存的 `solutions.json`。运行日志、建议命令和已执行命令要区分，不把计划写成已完成记录。

## 6. 如何从 GitHub 下载并部署

### 6.1 准备工具和访问权限

Windows 先安装 Git 与 Python 3.12，打开 PowerShell 检查：

```powershell
git --version
python --version
```

项目仓库是私有仓库，需要使用 `xzx157` 账号或已获授权的协作者账号。HTTPS 克隆时按 Git 凭据管理器提示登录；网页 Download ZIP 同样需要仓库访问权限。部署只需要 CPU，不需要安装 CUDA。

### 6.2 克隆到指定 workarea

下面适用于**还没有本地项目目录**的情况。已经有目录时跳到 6.6 更新，不要覆盖或重复克隆。

```powershell
$workarea = 'C:\Users\zixiang\OneDrive\Desktop\final_project\workarea'
New-Item -ItemType Directory -Force -Path $workarea | Out-Null
Set-Location -LiteralPath $workarea
git clone --branch project/baseline --single-branch https://github.com/xzx157/floorset-project.git floorset-project
Set-Location -LiteralPath (Join-Path $workarea 'floorset-project')
git branch --show-current
git remote -v
```

预期当前分支为 `project/baseline`，`origin` 指向我们的 GitHub 项目。新克隆会包含代码、guide、log、版本方案、轻量测试记录和公开验证数据，**不会包含 `.venv`、完整训练集或以前的本地原始输出**。

如果选择网页 Download ZIP，需要解压到 workarea，并在包含 `GUIDE.md` 的目录执行后续命令。ZIP 不含 `.git`，不能直接使用 6.6 的拉取/提交命令；需要版本管理时优先使用 `git clone`。

### 6.3 创建环境并安装依赖

确认当前目录是刚克隆的仓库根目录，再执行：

```powershell
python -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
& '.\.venv\Scripts\python.exe' -m pip install -r docs/environment-windows-cpu.txt
& '.\.venv\Scripts\python.exe' -m pip check
```

这里安装的是项目已验证的 Windows CPU 依赖版本快照，包含官方比赛所需的库。先从 CPU 索引安装 torch，再安装快照中的其余版本。根目录和比赛子目录还各有官方 `requirements.txt`；首次部署按上面一套命令即可，不要交替执行几套安装方案。

直接指定 `.venv` 的解释器，无需执行激活脚本。`.venv` 不随 GitHub 下载，换电脑或换操作系统时应重新创建，不能复制 Windows 环境到 Linux。

### 6.4 确认数据和环境

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
& '.\.venv\Scripts\python.exe' -c "from pathlib import Path; files=list(Path('LiteTensorDataTest').glob('config_*/*.pth')); print('验证数据文件数:',len(files)); assert len(files)==200"
& '.\.venv\Scripts\python.exe' -c "import torch; print('torch:',torch.__version__); print('CUDA可用:',torch.cuda.is_available())"
```

文件数应为 `200`。CPU 环境显示 CUDA 不可用是正常的。首次部署不需要执行 `training_example.py` 或 `--training`；它们会进入完整训练数据路径，与验证基线是两件事。

### 6.5 用统一脚本确认部署成功

在仓库根目录运行一个真实样例的完整测试：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --optimizer experiments/versions/v000_baseline/my_optimizer.py --case-ids 0
```

预期最后出现 `PASS: pipeline`，终端会显示新建报告目录。脚本功能、参数、输入输出文件及结果判断统一见 **4.4 节**；无需分别执行多条检查命令。该命令测试原始基线；测试其他版本只需改变 --optimizer 路径，见 4.4～4.5 节。出现 `feasible=False` 时查看约束诊断。

至此完成“从 GitHub 下载 → 创建环境 → 确认数据 → 跑通测试”。需要小、中、大三个规模时去掉 `--case-ids 0` 即可。

### 6.6 已有仓库如何更新和同步

以下命令从仓库根目录执行。先查看工作区，避免直接覆盖未保存的算法修改：

```powershell
git status --short
git pull --ff-only origin project/baseline
```

工作区有改动时，先根据需要提交或妥善保存，再拉取。依赖快照变化后重新执行相应安装步骤；只改文档时无需重建环境。

需要参考官方更新时，可以为新克隆补充上游远端：

```powershell
git remote add upstream https://github.com/IntelLabs/FloorSet.git
git fetch upstream
```

`upstream` 已存在时不要重复 add。`origin` 是我们的项目，用于同步；`upstream` 是官方来源，fetch 不会自动合并或替换算法。

完成修改、检查与日志更新后，选择实际修改文件提交并推送，例如：

```powershell
git status --short
git add GUIDE.md LOG.md
git commit -m "Update project documentation"
git push origin project/baseline
```

文件名与提交说明应对应实际改动。虚拟环境、凭据、原始输出、训练数据和模型权重不提交；官方已跟踪的公开验证文件继续随仓库保存。


## 7. 在 newhina 上部署

先在服务器指定工作目录克隆相同分支；下面的 Linux 命令是迁移指南，尚未在 newhina 实测：

```bash
git clone --branch project/baseline --single-branch https://github.com/xzx157/floorset-project.git floorset-project
cd floorset-project
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r iccad2026contest/requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -X utf8 scripts/test_optimizer.py --optimizer experiments/versions/v000_baseline/my_optimizer.py --case-ids 0 --threads 2
```

Linux 示例使用官方比赛依赖范围，不假定 Windows 依赖快照已在服务器验证。具体 Python 版本、安装方式、目录和作业调度遵守实验室规定；私有仓库访问需要该服务器上的 GitHub 授权。

不要搬运 Windows `.venv`。从一个活动求解进程、2 个计算线程开始；线程设置不替代实验室 CPU 配额。128 核是共享资源总量，不代表一次实验要使用 128 核。完整训练数据需要时集中保存一份，不复制到每个实验目录。

## 8. 官方资料入口

- [比赛官网 Problem C](https://www.iccad-contest.org/Problems.html)
- [本次固定版本的比赛说明](https://github.com/IntelLabs/FloorSet/blob/aadddcc2238695eb21e6542b8a6cd9e9fe6b80fa/iccad2026contest/README.md)
- [本次固定版本的基线模板](https://github.com/IntelLabs/FloorSet/blob/aadddcc2238695eb21e6542b8a6cd9e9fe6b80fa/iccad2026contest/optimizer_template.py)
- [本次固定版本的评测器](https://github.com/IntelLabs/FloorSet/blob/aadddcc2238695eb21e6542b8a6cd9e9fe6b80fa/iccad2026contest/iccad2026_evaluate.py)
- [官方数据文件](https://huggingface.co/datasets/IntelLabs/FloorSet/tree/main)

# FloorSet 项目使用指南

本文面向初次接触项目的同学，说明如何从 GitHub 下载并部署、理解 `my_optimizer.py` 的输入输出，以及修改算法后如何验证和测试。

- 项目仓库：[xzx157/floorset-project](https://github.com/xzx157/floorset-project)，私有仓库。
- 默认分支：`project/baseline`。
- [LOG.md](LOG.md) 单独记录仓库操作、执行命令、检查与发布结果；本指南只维护当前使用方式。
- 实验测量与诊断保存在 [reports/](reports/BASELINE_SMOKE_20261011.md)。

## 1. 项目目标与当前基线

项目对应 ICCAD 2026 Problem C：The FloorSet Challenge。给定模块面积、连线、外部引脚和约束，算法需要输出每个矩形模块的位置与宽高，让布局紧凑、连线较短，并满足约束。

当前 `iccad2026contest/my_optimizer.py` 与官方 `optimizer_template.py` 逐字节一致，采用 B*-tree + 模拟退火，没有增加神经网络或约束修复。官方参考版本为 `aadddcc2238695eb21e6542b8a6cd9e9fe6b80fa`，保留 Apache-2.0 许可证。

公开验证集随仓库提供：100 个样例，每例 21～120 个模块，共 200 个 `.pth` 文件，展开后约 267 MB。部署 CPU 基线不需要完整训练集，也不需要 GPU。Hugging Face 上约 69 MB 的验证包是压缩大小。

第一次部署按第 6 节操作；准备修改算法时先看第 4 节。当前基线未完整处理比赛约束，因此“流程通过”和“输出合法布局”需要分别判断。

## 2. 实际目录与阅读顺序


```text
floorset-project/
├─ .git/                            独立的 Git 仓库元数据
├─ .venv/                           本次创建的本地 CPU Python 环境；不纳入 Git
├─ .gitignore                       官方内容基础上追加本地环境/输出排除项
├─ LICENSE                          官方许可证
├─ README.md                        官方项目说明，保留原样
├─ GUIDE.md                         使用指南：部署、接口、修改后的验证
├─ LOG.md                           操作日志：变更、命令、检查和发布结果
├─ lite_dataset.py                  官方训练数据读取实现
├─ lite_dataset_test.py             官方验证数据读取实现
├─ liteLoader.py                    官方训练数据入口/演示
├─ litetestLoader.py                官方验证数据入口/演示
├─ utils.py / cost.py / visualize.py 官方通用辅助代码
├─ prime*.py                        官方 Prime 数据相关代码，本次不运行
├─ LiteTensorDataTest/              官方 Git 仓库已附带公开验证集
│  └─ config_21 ... config_120/      每个目录 1 个输入文件和 1 个标签文件
├─ data/ images/ notebooks/         官方附带资料，保留原样
├─ inteltest_layouts/               官方附带资料，保留原样
├─ iccad2026contest/
│  ├─ README.md                     比赛框架说明
│  ├─ requirements.txt              本次使用的比赛依赖清单
│  ├─ FloorplanningContest_ICCAD_2026_v10.pdf
│  ├─ iccad2026_evaluate.py          官方入口、几何检查、评分与训练辅助函数
│  ├─ optimizer_template.py         官方 B*-tree + 模拟退火模板
│  ├─ my_optimizer.py               新增：官方模板的原样副本
│  └─ training_example.py           官方训练示例，本次不运行
├─ scripts/
│  ├─ run_baseline.py               新增：固定种子、限制线程后调用官方 CLI
│  ├─ smoke_test.py                 原始基线专用的一致性和集成检查
│  ├─ test_optimizer.py             一键验证、测试、归档与版本重跑入口
│  └─ experiment_store.py           版本快照、设计/结果绑定及索引生成
├─ experiments/                     每版方案、算法和全部测试结果；大输出留在本地
│  ├─ INDEX.md / README.md           自动结果索引与版本使用说明
│  └─ versions/v000_baseline/        DESIGN.md、my_optimizer.py 和 runs/ 测试结果
├─ tests/test_experiment_store.py    归档功能回归测试
├─ docs/
│  └─ environment-windows-cpu.txt   本次环境的依赖版本快照
└─ reports/
   ├─ BASELINE_SMOKE_20261011.md     本次测试的人类可读报告
   ├─ baseline_smoke_20261011.json   本次测试的机器可读记录
   ├─ MIGRATION_CHECK_20261011.md    移动目录后的复验与发布记录
   ├─ smoke/                        原始基线测试输出；不纳入 Git
   ├─ manual/                       早期部署复验和工具测试输出；不纳入 Git
   └─ experiments/                  旧版工具测试输出；新结果在各版本 runs/ 中
```

建议阅读顺序：本文 → [`my_optimizer.py`](iccad2026contest/my_optimizer.py) 中的 `MyOptimizer` → [`iccad2026contest/README.md`](iccad2026contest/README.md) → [`iccad2026_evaluate.py`](iccad2026contest/iccad2026_evaluate.py) 中的 `ContestEvaluator.evaluate()`。

前面讨论过的 `solver/initialization.py`、`solver/search.py`、`solver/repair.py`、`solver/checks.py`，以及 `train.py`、`model.py`、`checkpoints/` 都是后续扩展位置，**当前没有创建这些空文件**。现阶段保持一个完整且未改动的官方基线，便于之后做公平对比。

## 3. 代码结构分析图与调用关系

下面的图以 Mermaid 保存。支持 Mermaid 的 Markdown 查看器会直接显示图；不支持时可阅读节点文字及箭头，或在支持 Mermaid 的编辑器中预览本文。

### 图一：真实评测调用关系

```mermaid
flowchart TD
    A["启动 scripts/test_optimizer.py"] --> V["experiment_store.py 校验或创建版本快照"]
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
    N --> O["绑定本次设计与配置，归档轻量结果并更新 INDEX.md"]
    style I fill:#fff0b3,stroke:#b8860b,stroke-width:3px
```

`test_optimizer.py` 配置线程与种子，直接调用官方验证、评测和重评分函数，并保存诊断；`run_baseline.py` 保留作为官方 CLI 的底层运行器。`_load_optimizer()` 通过文件路径导入求解器，并创建对象。评测器把每道题交给同一个求解器对象的 `solve()` 方法。黄色节点是未来主要修改的位置。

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

文件名是 [`iccad2026contest/my_optimizer.py`](iccad2026contest/my_optimizer.py)，其中的入口类为 `MyOptimizer`。官方评测器导入这个类，创建对象，再逐个调用 `solve()`；它不是读取命令行文件并独立运行的脚本。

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

在仓库根目录运行统一脚本 [`scripts/test_optimizer.py`](scripts/test_optimizer.py)，通过参数指定算法文件、用例及是否保留快照。可以同时维护 `my_optimizer1.py`、`my_optimizer2.py`、`my_optimizer3.py`，每次选择其中一个；文件必须已存在，脚本不会自动创建这些算法。

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --optimizer iccad2026contest/my_optimizer.py --case-ids 0 49 99 --snapshot
```

**功能**：检查语法和本地数据 → 官方接口虚拟样例验证 → 真实样例求解 → 检查异常、模块数量、四列有限数值和正宽高 → 保存布局并调用官方函数重评分，核对合法性、成本和线长/面积差距 → 输出硬约束与软约束诊断。评分逻辑直接使用官方实现；参考标签只参与评测和提取官方允许提供的固定/预放置信息，不向算法传入完整答案。

省略 `--optimizer` 时使用 `iccad2026contest/my_optimizer.py`，省略用例时测试 ID `0、49、99`，对应 `21、70、120` 个模块。真实评测复用同一个求解器对象；虚拟验证完成后重置随机种子。默认种子 `20261011`，计算线程 `2`，算子间线程 `1`，顺序测试、不下载训练集、不需要 GPU。算法从版本内的 my_optimizer.py 运行，官方评分与读取代码共用仓库原文件；关闭快照时算法使用临时副本。120 模块基线此前单例约需 90 秒，修改后耗时取决于算法。

常用参数只有下面三组：

| 参数 | 功能 |
|---|---|
| `--optimizer iccad2026contest/my_optimizer2.py` | 指定这次测试的算法文件，可换成 1、2、3 等不同文件 |
| `--case-ids 0 49` / `--all` | 指定不重复的用例 ID，范围 0～99；`--all` 表示全部 100 例，两者互斥 |
| `--snapshot` / `--no-snapshot` | 保留 / 不保留本次源码、结果及日志快照；**默认保留**，所以可省略 `--snapshot` |

例如，指定一个用例做快速检查；临时试跑时关闭快照：

```powershell
# 快速检查并保留快照（默认开启）
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --optimizer iccad2026contest/my_optimizer.py --case-ids 0

# 同一个算法和用例，只看终端结果，不留下本次快照
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --optimizer iccad2026contest/my_optimizer.py --case-ids 0 --no-snapshot

# 完整公开验证集：顺序跑 100 例，耗时较长
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --all
```

下面是需要时再使用的其他参数：

| 可选参数 | 功能 |
|---|---|
| `--version v001_fixed_shapes` | 新建或复用命名算法版本；代码有变化时必须换版本号 |
| `--from-version v000_baseline` | 直接运行已归档的旧代码，不读取当前工作算法 |
| `--design 路径 --note 文字` | 可选的新版本说明来源及运行备注；通常直接编辑版本的 DESIGN.md 即可 |
| `--data-path 路径` | 指向包含 `LiteTensorDataTest/` 的目录，默认仓库根目录 |
| `--output-dir reports/manual/exp001` | 覆盖默认原始结果目录；必须不存在或为空；与 `--no-snapshot` 互斥 |
| `--seed 20261011 --threads 2` | 固定随机种子和 CPU 线程数，便于算法对比 |
| `--require-feasible` | 增加“所有测试布局必须合法”的验收要求 |

**输入文件**：

| 路径 | 用途 |
|---|---|
| `--optimizer` 指定的 `.py` 文件 | 待测试算法，默认 `iccad2026contest/my_optimizer.py`；脚本加载该文件并调用 `MyOptimizer.solve()` |
| `LiteTensorDataTest/config_21…config_120/litedata_1.pth` | 100 个样例的面积、连线、引脚与约束 |
| 同目录的 `litelabel_1.pth` | 官方评测参考布局与指标，以及固定/预放置模块信息来源 |
| `iccad2026contest/iccad2026_evaluate.py` 等官方代码 | 接口验证、数据读取和评分依赖 |

脚本要求这套公开验证数据完整存在，共 200 个 `.pth` 文件；缺少文件时直接报告失败，不触发自动下载。选择单例时实际求解与评分只读取该例的数据。

**输出文件与命名**：默认保留快照，每次按“算法文件名（不含 `.py`）+ 用例 ID + 时间 + 种子”生成运行名。例如选择 `my_optimizer2.py` 和用例 `0、49`：

```text
运行名：my_optimizer2__cases_0-49__20261011_171500_123456_seed20261011
全部结果：experiments/versions/版本号/runs/运行名/
```

命名中的 `0-49` 表示选中的两个 ID `0、49`，不是区间；全部 100 例记为 `cases_all100`。很长的用例列表会在目录名中缩写并附上指纹，完整顺序仍记录在配置和摘要中。时间避免同算法、同用例重复运行时覆盖旧结果；换用另一个算法文件会出现不同文件名前缀。

同一运行目录保存下面六个输出文件及 `config.json`，同时更新 `experiments/INDEX.md`。版本目录只保存一份 `DESIGN.md` 和 `my_optimizer.py`。配置、摘要、诊断可提交 GitHub；完整结果、坐标、重评分和日志在本地保留并被 Git 忽略。省略版本号时按算法文件哈希生成 `auto_…`；命名版本的用法见 4.5 节。

| 文件 | 内容与用途 |
|---|---|
| `summary.json` | 首先看它：`pipeline_passed`、`all_feasible`、退出码、失败阶段/原因、逐例结果、种子、环境版本、算法 SHA256 和实际命令 |
| `run.log` | 完整终端日志、官方进度与异常堆栈，定位错误时使用 |
| `result.json` | 官方评测结果：逐例 `error`、合法性、成本、线长/面积差距、真实求解耗时和布局 |
| `solutions.json` | 可再次交给官方评分器的布局文件：逐例 `test_id`、`block_count`、`positions`；每行坐标为 `(x,y,w,h)` |
| `rescore.json` | 从已保存坐标重新评分得到的结果，脚本自动核对与原评测一致 |
| `diagnostics.json` | 逐例完整官方诊断，包括重叠、面积、固定尺寸/预放置、边界、分组与 MIB 违反数；诊断时 runtime 统一为 1，真实耗时看 `result.json` |

开启快照时，中途出错也会保留 `summary.json` 和 `run.log`；后续文件只有运行到对应阶段才会生成。参数错误或拒绝覆盖旧目录时，命令行解析器返回 `2`，不创建本次报告。

使用 **`--no-snapshot`** 时仍完成全部验证和评分，只在终端显示结果与异常；本次源码及六个结果文件放在临时目录，正常结束、检测到错误或按 Ctrl+C 中断后均清理，不新增持久版本、运行归档或索引记录，也不删除已有快照。此模式不能搭配 `--output-dir` 或 `--rebuild-index`；强制结束进程或断电可能留下临时目录。

**如何判断结果**：退出码 `0` 表示测试流程通过，`1` 表示语法、依赖、接口、执行、输出或重评分检查失败（主动中断也按失败记录）；使用 `--require-feasible` 时，流程通过但有不合法布局会退出 `2`。PowerShell 中用 `$LASTEXITCODE` 查看。`pipeline_passed=true` 与 `all_feasible=false` 可以同时出现，当前官方基线就是这种情况；先看 `diagnostics.json` 的硬约束违反，再改算法。

比较修改前后结果时使用相同样例顺序、种子、线程、机器和搜索预算，并保留快照以供回看。当前本地官方评分的 RuntimeFactor 为 1，真实速度应另外比较 `runtime_seconds`。同一种子下，单例与多例连续运行会消耗不同随机数，不保证布局相同。基线专用的 `smoke_test.py` 仍保留用于核对原始模板，但日常部署和修改验证统一使用本节脚本；实际操作另记入 [LOG.md](LOG.md)。


### 4.5 每个版本只保留方案、算法和测试结果

```text
experiments/
├─ README.md / INDEX.md                 使用说明与结果总索引
└─ versions/v000_baseline/
   ├─ DESIGN.md                        本版唯一的方案说明
   ├─ my_optimizer.py                  本版唯一的算法文件
   └─ runs/
      └─ 算法名__cases_用例__日期_时间_seed种子/
         ├─ config.json                本次参数、环境、代码与数据指纹
         ├─ summary.json               首先查看：流程、合法性、成本和耗时
         ├─ diagnostics.json           各类约束违反数量
         ├─ result.json                完整官方评测结果
         ├─ solutions.json             模块坐标 (x,y,w,h)
         ├─ rescore.json               保存布局后的重评分
         └─ run.log                    日志和异常
```

官方评测和数据读取代码由所有版本共用仓库中的原文件。版本目录不复制这些代码，也没有 `source/`、`drafts/`、`manifest.json`，每次测试不再重复保存 `DESIGN.md`。算法指纹、公共评测代码指纹等直接记录在运行配置中。

**建立新版本**：下面以尚未创建的 `v001` 为例，将上一版的方案和算法复制过去，然后直接编辑新目录中的两个文件：

```powershell
New-Item -ItemType Directory -Path experiments/versions/v001 | Out-Null
Copy-Item experiments/versions/v000_baseline/my_optimizer.py experiments/versions/v001/my_optimizer.py
Copy-Item experiments/versions/v000_baseline/DESIGN.md experiments/versions/v001/DESIGN.md
```

修改 `experiments/versions/v001/my_optimizer.py` 的算法，在同目录 `DESIGN.md` 写目标、参数、相对上一版的变化及已知问题，再测试：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --optimizer experiments/versions/v001/my_optimizer.py --version v001 --case-ids 0
```

结果直接出现在 `experiments/versions/v001/runs/运行名/`，不用去另一个目录查找。先打开 [INDEX.md](experiments/INDEX.md)，点击版本看 `DESIGN.md`，点击运行看 `summary.json`。

**同一版本增加测试**：算法保持不变，沿用版本号即可，每次都会新增独立运行目录：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --from-version v001 --case-ids 0 49 99
```

第一次测试后，代码指纹会写入配置；此后检测到该版本算法改变会拒绝继续测试。继续改算法时建立 `v002`，保留 `v001` 的代码和结果。`DESIGN.md` 可以补充结果分析；每次配置记录当时说明文件的指纹，不再另存说明副本。

也可继续使用 `--optimizer iccad2026contest/my_optimizer1.py --version v001` 注册尚不存在的版本：脚本把所选算法保存为该版本的 `my_optimizer.py`，自动生成待填写的 `DESIGN.md`；文件原名仍写入本次配置和运行名。

代码、方案及配置/摘要/诊断可提交 GitHub；`result.json`、`solutions.json`、`rescore.json`、`run.log` 保存在同一运行目录，但由 Git 忽略。关闭快照时不新增这些持久文件。详细文件用途见 [experiments/README.md](experiments/README.md)。


## 5. 测试结果如何阅读与归档

“通过”应明确是哪一层：

| 层次 | 看什么 | 表示什么 |
|---|---|---|
| 程序能执行 | 导入、接口、退出码、JSON 的 `error` | 能接收输入、执行并返回结果 |
| 输出格式正确 | 长度、四列、有限数字、正宽高 | 框架可以读取布局 |
| 布局合法 | `is_feasible` 与硬约束诊断 | 满足不重叠、面积、固定/预放置要求 |
| 布局质量 | 线长、包围盒、软约束、成本与耗时 | 在合法性基础上比较性能 |

成本越低越好；不合法成本为 10，总分使用 `exp(n/12)` 加权，因此大规模样例更重要。分组、MIB 同尺寸、边界属于软约束，违反会增加惩罚。

原始基线的 21、70、120 模块样例均跑通求解、保存和重评分，但因固定尺寸/预放置违反被判不合法。实际测量见 [基线测试报告](reports/BASELINE_SMOKE_20261011.md) 和 [机器可读记录](reports/baseline_smoke_20261011.json)。这些是对照结果，不是对未来改进算法的验收结论。

文档职责：

- `GUIDE.md`：当前如何部署、如何理解接口、如何测试。
- `LOG.md`：实际做了什么、执行了什么命令、结果和提交信息。
- `reports/` 中的摘要：某次实验的条件、测量与结论。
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

预期当前分支为 `project/baseline`，`origin` 指向我们的 GitHub 项目。新克隆会包含代码、guide、log、报告和公开验证数据，**不会包含 `.venv`、完整训练集或以前的本地原始输出**。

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
& '.\.venv\Scripts\python.exe' -X utf8 scripts/test_optimizer.py --from-version v000_baseline --case-ids 0
```

预期最后出现 `PASS: pipeline`，终端会显示新建报告目录。脚本功能、参数、输入输出文件及结果判断统一见 **4.4 节**；无需分别执行多条检查命令。该命令测试仓库已保存的原始基线；测试工作算法及新版本见 4.4～4.5 节。出现 `feasible=False` 时查看约束诊断。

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
.venv/bin/python -X utf8 scripts/test_optimizer.py --from-version v000_baseline --case-ids 0 --threads 2
```

Linux 示例使用官方比赛依赖范围，不假定 Windows 依赖快照已在服务器验证。具体 Python 版本、安装方式、目录和作业调度遵守实验室规定；私有仓库访问需要该服务器上的 GitHub 授权。

不要搬运 Windows `.venv`。从一个活动求解进程、2 个计算线程开始；线程设置不替代实验室 CPU 配额。128 核是共享资源总量，不代表一次实验要使用 128 核。完整训练数据需要时集中保存一份，不复制到每个实验目录。

## 8. 官方资料入口

- [比赛官网 Problem C](https://www.iccad-contest.org/Problems.html)
- [本次固定版本的比赛说明](https://github.com/IntelLabs/FloorSet/blob/aadddcc2238695eb21e6542b8a6cd9e9fe6b80fa/iccad2026contest/README.md)
- [本次固定版本的基线模板](https://github.com/IntelLabs/FloorSet/blob/aadddcc2238695eb21e6542b8a6cd9e9fe6b80fa/iccad2026contest/optimizer_template.py)
- [本次固定版本的评测器](https://github.com/IntelLabs/FloorSet/blob/aadddcc2238695eb21e6542b8a6cd9e9fe6b80fa/iccad2026contest/iccad2026_evaluate.py)
- [官方数据文件](https://huggingface.co/datasets/IntelLabs/FloorSet/tree/main)

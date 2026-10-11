# FloorSet 项目 guide：从官方基线跑通第一次实验

更新日期：2026-10-11（北京时间）。本文是项目过程记录；每次修改算法、环境或实验流程后，应同步更新本文的操作记录与结果链接。

## 1. 本次建立的是什么

本项目研究 ICCAD 2026 Problem C：The FloorSet Challenge。任务是给定模块面积、模块连线、外部引脚和布局约束，输出各模块的位置与尺寸。可以把它理解为：把许多有连接关系的矩形安排到平面上，让布局紧凑、连线较短，并满足约束。

本次目标仅是建立可复现的官方基线实验：**复制官方仓库 → 复制官方基线 → 准备 CPU 环境 → 检查接口 → 对真实公开样例求解 → 保存布局 → 重新评分。** 当前没有增加约束修复、神经网络或新的优化算法。

- 新仓库目录：`floorset-project/`，有自己的 `.git/`，独立于外层研究资料目录的 Git 仓库。
- 当前统一工作目录：`C:\Users\zixiang\OneDrive\Desktop\final_project\workarea\floorset-project`。代码、`.git`、`.venv`、验证数据、guide 与本地实验输出均放在这个目录内。
- 来源：<https://github.com/IntelLabs/FloorSet>。
- 官方版本：`aadddcc2238695eb21e6542b8a6cd9e9fe6b80fa`。以该固定版本为准，避免官网或代码后续更新导致复现差异。
- 最初通过浅克隆复制该版本，发布前执行 `git fetch --unshallow upstream` 补齐官方历史；上游远端命名为 `upstream`，用于查询官方更新。
- 开发分支为 `project/baseline`。项目附加文件随后在此分支提交，官方历史与项目改动分开记录。
- 官方 Apache-2.0 `LICENSE` 保留。
- `iccad2026contest/my_optimizer.py` 是 `optimizer_template.py` 的逐字节复制，未调整退火参数、代价函数或约束处理。
- 新增两个脚本只处理运行配置和流程检查，不改变官方求解器、评测器或数据。

GitHub 项目仓库：[xzx157/floorset-project](https://github.com/xzx157/floorset-project)，按私有仓库发布。`origin` 指向项目仓库，用于推送；`upstream` 指向 IntelLabs 官方仓库，用于查询官方更新。项目不向 `upstream` 推送。

## 2. 实际目录与阅读顺序

```text
floorset-project/
├─ .git/                            独立的 Git 仓库元数据
├─ .venv/                           本次创建的本地 CPU Python 环境；不纳入 Git
├─ .gitignore                       官方内容基础上追加本地环境/输出排除项
├─ LICENSE                          官方许可证
├─ README.md                        官方项目说明，保留原样
├─ GUIDE.md                         本文：初学者阅读入口、操作与复现记录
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
│  └─ smoke_test.py                 新增：顺序执行基础集成测试并保存日志
├─ docs/
│  └─ environment-windows-cpu.txt   本次环境的依赖版本快照
└─ reports/
   ├─ BASELINE_SMOKE_20261011.md     本次测试的人类可读报告
   ├─ baseline_smoke_20261011.json   本次测试的机器可读记录
   ├─ MIGRATION_CHECK_20261011.md    移动目录后的复验与发布记录
   ├─ smoke/                        原始基线测试输出；不纳入 Git
   └─ manual/migration/             迁移后单例复验输出；不纳入 Git
```

建议阅读顺序：本文 → [`my_optimizer.py`](iccad2026contest/my_optimizer.py) 中的 `MyOptimizer` → [`iccad2026contest/README.md`](iccad2026contest/README.md) → [`iccad2026_evaluate.py`](iccad2026contest/iccad2026_evaluate.py) 中的 `ContestEvaluator.evaluate()`。

前面讨论过的 `solver/initialization.py`、`solver/search.py`、`solver/repair.py`、`solver/checks.py`，以及 `train.py`、`model.py`、`checkpoints/` 都是后续扩展位置，**当前没有创建这些空文件**。现阶段保持一个完整且未改动的官方基线，便于之后做公平对比。

## 3. 代码结构分析图与调用关系

下面的图以 Mermaid 保存。支持 Mermaid 的 Markdown 查看器会直接显示图；不支持时可阅读节点文字及箭头，或在支持 Mermaid 的编辑器中预览本文。

### 图一：真实评测调用关系

```mermaid
flowchart TD
    A["命令行启动 scripts/run_baseline.py"] --> B["设置 CPU 线程数和随机种子"]
    B --> C["执行官方 iccad2026_evaluate.py 的 main()"]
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
    M --> N["保存结果 JSON 与可选的布局 JSON"]
    style I fill:#fff0b3,stroke:#b8860b,stroke-width:3px
```

`run_baseline.py` 不复制评测逻辑。它先配置随机数和线程，再执行官方入口。`_load_optimizer()` 通过文件路径导入求解器，并创建对象。评测器把每道题交给同一个求解器对象的 `solve()` 方法。黄色节点是未来主要修改的位置。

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

## 4. 输入输出与以后应该改哪里

`MyOptimizer.solve()` 的签名要保留，输出必须是与模块编号一一对应的列表：

```python
[(x0, y0, w0, h0), (x1, y1, w1, h1), ...]
```

| 参数 | 含义 |
|---|---|
| `block_count` | 模块数 |
| `area_targets` | 各模块目标面积 |
| `b2b_connectivity` | 模块间连接，包含权重 |
| `p2b_connectivity` | 引脚到模块的连接，包含权重 |
| `pins_pos` | 固定外部引脚的位置 |
| `constraints` | 五列：固定形状、预放置、MIB、分组、边界 |
| `target_positions` | 固定形状的宽高或预放置的位置与宽高，其他项隐藏 |

坐标 `(x, y)` 表示矩形左下角。训练标签 `fp_sol` 的顺序是 `(w, h, x, y)`，与求解器输出的 `(x, y, w, h)` 不同，以后训练时必须转换。

未来修改入口：

| 位置 | 当前内容 | 未来可改内容 |
|---|---|---|
| `MyOptimizer.__init__()` | 官方退火参数 | 搜索参数、模型加载、一次性预计算 |
| `MyOptimizer.solve()` | 官方 B*-tree + SA | 初始布局、约束保护、搜索、修复与结果选择 |
| `MyOptimizer._cost()` | 简单线长与面积目标 | 用于引导搜索的代理目标 |
| `BStarTree.pack()` 与 move 方法 | 树解码与邻域操作 | 保留树路线时的布局和搜索改进 |
| 官方 `compute_cost()` | 正式评分公式 | 保持原样，用它评估算法 |

不要混淆我们搜索用的 `_cost()` 和官方判分用的 `compute_cost()`。前者决定搜索方向，后者决定最终实验结果。

比赛的硬约束包括不重叠、可变形模块面积容差、固定形状尺寸不变、预放置位置及尺寸不变；违反会判不合法并得到成本 `10`。分组、MIB 同尺寸、边界要求是软约束，会增加惩罚。分数越低越好；总分按 `exp(n/12)` 加权，所以大模块数样例更重要。本地评测把 RuntimeFactor 设为 `1.0`，仍应单独记录实际耗时。

## 5. 本次操作记录

| 顺序 | 实际操作 | 目的与说明 |
|---|---|---|
| 1 | 检查外层目录、Git 状态、目录层级中的 AGENTS.md | 避免覆盖现有研究文件；本次未发现适用的 AGENTS.md |
| 2 | `git ls-remote https://github.com/IntelLabs/FloorSet.git HEAD refs/heads/main` | 确认官方 main 当前提交与此前分析版本一致 |
| 3 | `git clone --depth 1 https://github.com/IntelLabs/FloorSet.git floorset-project` | 建立独立本地仓库，并保留全部官方文件和许可证 |
| 4 | `git remote rename origin upstream` | 将官方来源明确标为上游 |
| 5 | 复制 `optimizer_template.py` 为 `my_optimizer.py` | 建立我们自己的算法入口，当前字节完全相同 |
| 6 | 统计仓库自带验证文件 | 发现 100 个样例、200 个 `.pth` 文件，合计 266,800,092 字节，无需额外下载验证包 |
| 7 | 用本地 Python 3.12 创建 `.venv` | 原系统环境未安装比赛依赖，独立环境便于复现 |
| 8 | 从 PyTorch CPU 索引安装 torch，再安装比赛依赖清单 | 当前不需要 GPU，也不运行训练示例 |
| 9 | 追加 `.gitignore`，增加运行与基础测试脚本 | 排除环境和大输出；固定种子并控制线程；原样调用官方程序 |
| 10 | 执行基础集成测试并记录实际结果 | 接口检查，以及小、中、大三个真实样例的求解、保存、重评分 |
| 11 | 保存环境快照、原始日志、JSON 和结果摘要 | 以后可以检查“使用什么环境、执行什么命令、得到什么结果” |
| 12 | 核对官方文件差异和基线哈希 | 确认只有项目附加文件和忽略规则发生变化，官方算法及评测器保持原样 |
| 13 | 建立 `project/baseline` 开发分支 | 后续在项目分支保存实验进展，保留 `upstream/main` 作为官方对照 |
| 14 | 对已保存布局再次调用官方检查函数，导出完整诊断 | 未重新求解；核对不合法原因，补充尺寸/预放置违反计数与软约束计数 |
| 15 | 将整个仓库从最初研究目录移动到 `final_project/workarea/floorset-project` | 遵照新的目录要求，保留 `.git`、`.venv`、数据、代码和日志 |
| 16 | 重新生成虚拟环境配置、激活脚本与 14 个 console entry points，以及 pip 别名 | Windows 启动脚本可能包含绝对路径；修复这些路径，保留已安装包 |
| 17 | 再次执行 `pip check`，复验接口与 test ID 0 的求解/保存/重评分 | 验证新位置可运行，输出位于 `reports/manual/migration/` |
| 18 | 补齐官方历史，将旧报告的文件路径改为仓库相对表示 | GitHub 可查看来源历史；历史报告保持原测量值，仅整理文件定位方式 |
| 19 | 用现有 Git 凭据确认账号 `xzx157`，创建私有项目仓库并配置 `origin` | 不把凭据写进代码、日志或仓库；环境与原始运行输出不推送 |
| 20 | 提交项目文件并推送 `project/baseline`，核对远端提交与本地一致 | 远端默认分支使用项目基线分支，以后可以从 GitHub 克隆 |

### 关于验证数据大小的补充

前面的讨论引用的是 Hugging Face 验证集**压缩包约 69 MB**。本次实际克隆发现，Git 仓库已经附带**展开后的验证文件约 267 MB**，两者不矛盾。这里直接使用 Git 仓库附带的数据，不重复下载压缩包。

训练集的 `worker_0` 等名称只是目录名，不意味着需要启动同样数量的进程。读取训练数据的类与读取验证数据的类不同；本次虽然会导入训练相关定义，但不会初始化训练 Dataset。

## 6. 如何在本地复现

以下 PowerShell 命令均从本仓库根目录执行。不要从外层研究目录执行相对路径命令。已经存在 `.venv` 时无需重复创建环境。

### 6.1 第一次安装环境

```powershell
Set-Location -LiteralPath 'C:\Users\zixiang\OneDrive\Desktop\final_project\workarea\floorset-project'
python -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
& '.\.venv\Scripts\python.exe' -m pip install -r iccad2026contest/requirements.txt
```

本次使用 Python 3.12.10。完整安装版本记录在 [`docs/environment-windows-cpu.txt`](docs/environment-windows-cpu.txt)。官方根目录也有 `requirements.txt`，本次采用的是比赛子目录的清单；不要把两套安装方式混在一起反复执行。上述命令固定 torch，其他依赖以官方范围安装；若要复现本次 Windows 环境的全部版本，第二条 pip 安装后用下面的清单替代比赛清单：

```powershell
& '.\.venv\Scripts\python.exe' -m pip install -r docs/environment-windows-cpu.txt
```

直接指定虚拟环境解释器，无需激活环境，也不依赖 PowerShell 的激活脚本权限。

### 6.2 一条命令执行基础测试

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
& '.\.venv\Scripts\python.exe' scripts/smoke_test.py
```

默认随机种子为 `20261011`，CPU 计算线程上限为 `2`，算子间线程数为 `1`。测试脚本依次启动子进程并等待其完成，没有进程池；运行时通常是一个等待中的测试父进程和一个活动评测子进程，不会同时跑三道题。

这三个样例分别在新进程中重置同一个种子。完整 100 例评测则在一次进程中连续消耗随机数，所以相同种子下，单独运行某个样例与整批运行到该样例，不保证得到相同布局。

默认检查内容：

1. `my_optimizer.py` 与模板逐字节一致；否则停止，防止把改进算法误称为原始基线。
2. 检查自带的 200 个验证文件存在，避免误触发下载。
3. 官方 `--validate` 检查文件、导入、类、接口和虚拟样例执行。
4. 对 test ID `0`、`49`、`99` 顺序运行官方 `--evaluate`；对应 `21`、`70`、`120` 个模块。
5. 确认没有被官方捕获的运行错误，输出数量正确、坐标有限、宽高为正。
6. 保存布局，用官方 `--score` 重新评分，并核对合法性与成本一致。
7. 将命令、环境版本、种子、线程数、耗时与结果写入 `reports/smoke/summary.json`。

这是**流程集成测试**，不是“全部布局必须合法”的算法质量测试，也不是完整 100 例评测。只有 Python 进程退出码为 0 还不够，因为官方评测器可能捕获求解错误并写入 JSON；所以脚本还会检查结果中的 `error` 字段。

### 6.3 单独查看接口检查

```powershell
& '.\.venv\Scripts\python.exe' scripts/run_baseline.py --threads 2 --seed 20261011 -- --validate iccad2026contest/my_optimizer.py
```

第一个 `--` 前面是我们运行器的参数，后面是原样传给官方评测器的参数。

### 6.4 单独运行一个真实样例

```powershell
New-Item -ItemType Directory -Force reports/manual | Out-Null
& '.\.venv\Scripts\python.exe' scripts/run_baseline.py --threads 2 --seed 20261011 -- --evaluate iccad2026contest/my_optimizer.py --test-id 0 --data-path . --save-solutions --output reports/manual/case_0.json
```

- `--test-id 0`：只跑第 0 个公开样例。
- `--data-path .`：数据根目录是当前仓库根目录，其下存在 `LiteTensorDataTest/`。不要写成 `./LiteTensorDataTest`，否则加载器会再拼一次该目录名。
- `--output`：指定评测结果 JSON 的位置，父目录需要先存在。
- `--save-solutions`：另外保存实际布局。官方将它写到**当前工作目录**的 `my_optimizer_solutions.json`，不跟随 `--output` 目录。
- `run_baseline.py` 不改变当前工作目录；相对路径始终相对于你启动命令的目录。

重新评分，不再运行搜索：

```powershell
& '.\.venv\Scripts\python.exe' scripts/run_baseline.py -- --score my_optimizer_solutions.json --data-path . --output reports/manual/case_0_rescore.json
```

### 6.5 未来运行全部 100 例

去掉 `--test-id` 就是完整验证。**本次基础测试没有执行这条命令。**

```powershell
& '.\.venv\Scripts\python.exe' scripts/run_baseline.py --threads 2 --seed 20261011 -- --evaluate iccad2026contest/my_optimizer.py --data-path . --save-solutions --output reports/manual/all_100.json
```

样例按顺序求解；完整评测会比三个样例更久。不同随机种子的多次实验也先顺序运行。

## 7. 结果如何理解

实际执行结果见 [`reports/BASELINE_SMOKE_20261011.md`](reports/BASELINE_SMOKE_20261011.md)，机器记录见 [`reports/baseline_smoke_20261011.json`](reports/baseline_smoke_20261011.json)。原始日志和坐标保存在本地的 `reports/smoke/`。

本次接口检查与三个样例的完整流程均通过。每个布局都能保存、重新加载，重评分的合法性和成本一致；没有运行异常。

| test ID | 模块数 | 本地 solve 耗时 / 秒 | 布局合法 | 成本 | 尺寸/预放置硬约束违反数 |
|---|---:|---:|---|---:|---:|
| 0 | 21 | 1.368 | 否 | 10.0 | 1 |
| 49 | 70 | 8.255 | 否 | 10.0 | 7 |
| 99 | 120 | 89.442 | 否 | 10.0 | 8 |

三个布局的重叠对数和面积违反数均为 0。表中最后一列来自官方 `dimension_violations`，它同时涵盖固定形状尺寸与预放置位置/尺寸，不只表示宽高错误。诊断调用的是官方检查函数，使用已保存坐标，没有重新搜索。本次完整环境下的大样例约需 90 秒，这也说明不能只依据模块数或 CPU 核数预估时间。

三个层次要分开看：

| 层次 | 对应检查 | 说明 |
|---|---|---|
| 环境与接口可运行 | 导入、`--validate`、退出码和 `error` 字段 | 程序是否能接题、执行、返回结果 |
| 布局合法 | `is_feasible`、重叠/面积/固定与预放置检查 | 解是否满足硬约束 |
| 合法解的质量 | 线长、面积、软约束违反、成本、耗时 | 在能用的解之间比较优劣 |

当前基线没有完整约束处理，因此真实样例不合法可能是算法局限，而不是环境坏了。我们保留官方基线作为之后改进的对照。未来优先提高合法率，再优化线长、紧凑程度、软约束与速度。

官方 `--visualize --test-id N` 显示的是验证数据的参考布局，不能直接当成我们的预测结果。要画自己的解，未来应读取保存的 `my_optimizer_solutions.json`；本次没有额外实现绘图程序。

## 8. newhina 上的运行方式与维护约定

本次测试在本地 Windows CPU 环境执行，没有测量 newhina 性能。上传/复制仓库到 Linux 服务器时，不复制 Windows 的 `.venv/`，应重新建环境；也不要把完整训练集复制到每份实验目录。

以下是迁移示例，需先进入服务器上的仓库根目录；具体 Python 和调度方式遵守实验室规定：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r iccad2026contest/requirements.txt
.venv/bin/python scripts/smoke_test.py --threads 2 --seed 20261011
```

这套 Linux 命令尚未在 newhina 上验证；服务器 Python 版本、网络及软件环境不同，可能需调整。运行器会限制相关数值库线程，但不替代服务器的 CPU 配额或调度系统。128 核是共享资源总量，不代表本项目要申请 128 核。当前从 1 个活动求解进程、2 个计算线程开始。

后续维护方式：

1. 每次改算法，记录修改文件、动机、种子、运行预算、环境和结果。不要只记录“更好”，要记录比较了哪些样例和指标。
2. `optimizer_template.py` 和官方评测器保留作为对照；未来主要修改 `my_optimizer.py`。
3. 未来改动 `my_optimizer.py` 后，当前“字节完全相同”的基线测试会按设计停止。那时应新建改进算法实验检查，或将基线单独保存在固定版本；不要删除一致性检查来掩盖版本差别。
4. 原始输出在 `reports/smoke/`，结果摘要和环境快照保留在版本控制中。`.gitignore` 不会移除官方已经跟踪的验证数据。
5. 同一台机器、同一线程配置下比较时间。固定种子便于当前环境复现，但不能保证不同操作系统、依赖版本的浮点和计时结果完全一致。
6. 使用 `git status --short` 查看改动；使用 `git remote -v` 查看远端。获取官方新版本前先保存本地工作，并核查规则与评分公式的变化，不要直接覆盖实验环境。

### GitHub 发布与以后同步

项目地址：<https://github.com/xzx157/floorset-project>。默认分支为 `project/baseline`，保留官方来源历史与 Apache-2.0 许可证。远端名称含义：

```text
origin    → https://github.com/xzx157/floorset-project.git  我们的项目，可推送
upstream  → https://github.com/IntelLabs/FloorSet.git       官方来源，用于 fetch
```

首次发布的命令结构：

```powershell
git fetch --unshallow upstream
git add .gitignore GUIDE.md docs scripts iccad2026contest/my_optimizer.py reports/BASELINE_SMOKE_20261011.md reports/baseline_smoke_20261011.json reports/MIGRATION_CHECK_20261011.md
git commit -m "Add reproducible official baseline setup and project guide"
git remote add origin https://github.com/xzx157/floorset-project.git
git push -u origin project/baseline
```

第一条仅用于最初的浅克隆；当前仓库已经补齐历史，以后不需要重复执行。GitHub 仓库由已登录账号创建为私有空仓库，再执行提交与推送。身份验证通过系统现有 Git 凭据完成，不在项目中存储 token。

以后修改完成，先运行适合本次改动的检查、更新 guide 与报告，再选择具体文件提交并推送：

```powershell
git status --short
git add GUIDE.md scripts/run_baseline.py
git commit -m "Describe the actual change"
git push
```

上面 `git add` 的文件名只是示例，应替换为实际修改文件。不要提交 `.venv/`、凭据、模型权重或大规模训练数据。官方已经跟踪的公开验证数据仍随 Git 仓库保存；忽略规则不会删除这些文件。

迁移复验详见 [`reports/MIGRATION_CHECK_20261011.md`](reports/MIGRATION_CHECK_20261011.md)。本地原始日志保留实验运行当时的路径；用于 GitHub 保存的历史机器报告统一使用 `<REPO_ROOT>` 占位符，以便迁移后定位。

## 9. 官方资料入口

- [比赛官网 Problem C](https://www.iccad-contest.org/Problems.html)
- [本次固定版本的比赛说明](https://github.com/IntelLabs/FloorSet/blob/aadddcc2238695eb21e6542b8a6cd9e9fe6b80fa/iccad2026contest/README.md)
- [本次固定版本的基线模板](https://github.com/IntelLabs/FloorSet/blob/aadddcc2238695eb21e6542b8a6cd9e9fe6b80fa/iccad2026contest/optimizer_template.py)
- [本次固定版本的评测器](https://github.com/IntelLabs/FloorSet/blob/aadddcc2238695eb21e6542b8a6cd9e9fe6b80fa/iccad2026contest/iccad2026_evaluate.py)
- [官方数据文件](https://huggingface.co/datasets/IntelLabs/FloorSet/tree/main)

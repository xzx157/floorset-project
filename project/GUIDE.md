# 环境与评测复现指南

本指南适用于传统方法和机器学习。所有命令默认从仓库根目录执行。算法示例与结果分别见[传统方法](traditional/README.md)和[机器学习路线](ml/README.md)。

## CPU 环境

A100 Transformer 的独立环境和服务器复现命令见
[Transformer 训练与验证](docs/TRANSFORMER_TRAINING.md)，依赖清单为
[environment-a100.txt](docs/environment-a100.txt)。完整 Transformer 已在 Linux A100 环境验收。Windows 的原有 CPU 清单用于传统对照；当前 v020 的 Numba/Clarabel 清单按课程 Linux Python 3.10 验证，不能直接照搬到此 Windows Python 3.12 环境；请按 A100 环境部署并取得匹配权重。

已验证的 Windows CPU 环境为 Python 3.12 和 PyTorch 2.14.1。初次部署时创建虚拟环境并检查依赖：

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r project/docs/environment-windows-cpu.txt
& $python -m pip install -r project/ml/initial_placement/requirements-test.txt
& $python -m pip check
```

统一评测入口要求 `LiteTensorDataTest/config_21` 到 `config_120` 下各有一对 `litedata_1.pth` 和 `litelabel_1.pth`。总计 200 个文件，训练数据另外获取。

```powershell
& $python -c "from pathlib import Path; files = list(Path('LiteTensorDataTest').glob('config_*/*.pth')); print(len(files)); assert len(files) == 200"
```

在 Linux 上，可用 `.venv/bin/python` 替换示例中的 Windows 解释器路径，并安装与所用 Python 版本兼容的 CPU 版 PyTorch。依赖范围见[官方评测依赖](../iccad2026contest/requirements.txt)。

## 官方求解接口

评测器导入 `MyOptimizer` 并实例化，在每个用例上调用：

```python
solve(block_count, area_targets, b2b_connectivity, p2b_connectivity,
      pins_pos, constraints, target_positions=None)
```

| 参数 | 单例格式 |
|---|---|
| `area_targets` | `[N]`，每个模块的目标面积 |
| `b2b_connectivity` | `[E,3]`，每行是模块编号、模块编号、连接权重 |
| `p2b_connectivity` | `[F,3]`，每行是引脚编号、模块编号、连接权重 |
| `pins_pos` | `[P,2]`，固定引脚坐标 |
| `constraints` | `[N,5]`，固定形状、预放置、MIB 组号、分组组号、边界位 |
| `target_positions` | `[N,4]`，按 `(x,y,w,h)` 提供已知几何 |

自由模块的 `target_positions` 四列为 `-1`。固定形状模块给定宽高，预放置模块给定全部四列。边界位左、右、上、下分别为 `1、2、4、8`，可组合为角。边界按求解后实际外接框计算。

输出是按原模块编号排列的 `block_count` 个 `(x,y,w,h)`，坐标指左下角，宽高必须为正，坐标必须非负（官方 Q19，本版本额外检查）。官方本地检查器检查重叠、自由模块面积 ±1%、固定尺寸和预放置几何。Grouping、MIB 和 Boundary 在可行解中计入软约束罚分。[官方评测器](../iccad2026contest/iccad2026_evaluate.py) · [官方题目说明](../iccad2026contest/README.md)

## 运行评测

传统基线和初始布局求解器共用 [test_optimizer.py](scripts/test_optimizer.py)。将 `--optimizer` 指向对应版本的 `my_optimizer.py`。命令见[传统方法](traditional/README.md)和[初始布局网络](ml/initial_placement/README.md)。

| 参数 | 用途 |
|---|---|
| `--case-ids 0 49 99` | 指定用例，默认即这三例，分别为 21、70、120 模块 |
| `--all` | 运行 100 个公开用例，与 `--case-ids` 互斥 |
| `--require-feasible` | 要求所有布局通过硬约束检查 |
| `--no-snapshot` | 只用于临时验证，退出后清理本次输出 |
| `--no-snapshot --export-dir <project 内的新目录>` | 调参时保留完整输出，实验版本保持可编辑 |
| `--threads 2 --seed 20261011` | 默认的评测线程与随机种子 |
| `--data-path <目录>` | 数据根目录，默认是仓库根目录 |
| `--note <说明>` | 保存运行备注 |
| `--rebuild-index` | 重建两条路线的实验索引 |

脚本检查接口、调用官方评分、保存坐标并重评分。退出码 `0` 表示流程通过，`1` 表示流程错误，指定 `--require-feasible` 时出现非法布局则返回 `2`。

评分下限、初始化和 solve 计时边界详见[评分与计时口径](docs/TIMING_AND_SCORING.md)。本地验证分不包含正式比赛的跨提交运行时间排名。

## 阅读评测结果

从路线的实验索引进入版本的 `runs/<运行名>/`。默认每次创建独立结果目录。

| 文件 | 查阅内容 |
|---|---|
| `summary.json` | 先看流程状态、可行数、成本和用时 |
| `diagnostics.json` | 逐例检查线长、面积及各类约束 |
| `config.json` | 运行条件、数据与算法指纹，机器学习版另记录权重指纹，多文件版本记录各 Python 源码指纹 |
| `solutions.json`、`result.json`、`rescore.json`、`run.log` | 实际坐标、完整评测、保存后重评分和日志，保存在本地 |

硬约束失败的单例成本为 10。可行成本结合相对参考线长与面积差距、软约束违反率，总代价按 `exp(n/12)` 加权。本地运行时间因子固定为 1，实测用时另行报告。评分的参考线长与面积来自数据标签。当前传统对照使用 GroupFlow。比较结果前，核对用例、评测器、预算和索引中的对比组。

## 建立新版本

在所选路线的 `experiments/versions/` 下新建目录，准备 `DESIGN.md` 和 `my_optimizer.py`。使用统一入口评测，新运行按版本归档。已有归档的求解器和默认权重受指纹保护。修改算法或重新训练用于正式评测的权重时，从新版本开始。[工作约定](AGENTS.md)


## 官方时间参考估分

完整公开验收后，使用 `project/scripts/score_report.py --summary <正式summary.json> --output <project内新目录>` 读取已有坐标及实测时间复算。严格匹配原始Alpha表并检查非负坐标，不使用隐藏Beta时间。

当前v020参考分0.739267，本地R=1为1.042542，100例硬合法且非负；不是榜单成绩。[公式各项](docs/TIMING_AND_SCORING.md)。原始坐标、日志留在服务器课程目录，Git保留配置、摘要与诊断。

内部工具默认保留原约束；`benchmark_holdout.py --mib-policy compatible-partition` 明确构造相容子组变体，`--mib-policy area-cohorts` 按输入同面积自由模块构造压力任务。变体不能称为官方实例；`--keep-errors` 将求解异常记为成本10而不筛掉样本。

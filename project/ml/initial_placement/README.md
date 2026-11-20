# 初始布局网络

`v001_graph` 是第一阶段的 CPU 基线。输入为官方求解接口提供的目标面积、连线、引脚、约束标志和已知几何。输出为通过合法化的 `(x, y, w, h)` 矩形列表，按原模块编号排列。公开用例 0、49、99 分别包含 21、70、120 个模块，三例均可行，保存坐标后重评分一致。本地加权成本为 6.5742。[评测记录](experiments/INDEX.md)

## 在 CPU 上复现

从仓库根目录运行，环境见 [CPU 环境](../../GUIDE.md#cpu-环境)。首次运行先获取分片并训练：

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B -X utf8 project/ml/initial_placement/fetch_training_sample.py
& $python -B -X utf8 project/ml/initial_placement/train.py
```

有权重后，直接评测三例：

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B -X utf8 project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v001_graph/my_optimizer.py --case-ids 0 49 99 --threads 2 --require-feasible
```

训练在版本目录的 `checkpoints/` 下生成 `model.pt` 和 `model.training.json`。默认评测加载该权重，在同一版本的 `runs/` 下归档结果。打开评测摘要后，可在本地同目录查看 `solutions.json` 中的实际坐标。

重复训练时可加 `--output project/ml/initial_placement/checkpoints/repeat.pt` 另存权重。要评测修改后的算法或权重，在本阶段的 `experiments/versions/` 新建版本，使用 `train.py --version <版本目录名>` 训练，再把评测路径指向新版本。训练分片、权重和完整评测输出保存在本地。

## 文件介绍

| 文件 | 职责 |
|---|---|
| [fetch_training_sample.py](fetch_training_sample.py) | 流式读取 Intel 发布的 Lite v2 压缩包，在取得指定成员后关闭连接 |
| [train.py](train.py) | 读取原始七字段分片，准备允许公开的几何条件和监督目标，训练并保存权重 |
| [input.py](experiments/versions/v001_graph/input.py) | 检查必需的几何条件，将面积、连线、引脚及约束编码成模型张量 |
| [model.py](experiments/versions/v001_graph/model.py) | 定义 `CenterModel`，逐模块预测归一化中心 |
| [output.py](experiments/versions/v001_graph/output.py) | 恢复中心坐标尺度，调用合法化并返回矩形 |
| [legalize.py](experiments/versions/v001_graph/legalize.py) | 保留预放置，处理固定尺寸和面积，在扫描线空位中落块 |
| [my_optimizer.py](experiments/versions/v001_graph/my_optimizer.py) | 加载权重并把输入、模型和输出串成官方 `MyOptimizer.solve()` |
| [DESIGN.md](experiments/versions/v001_graph/DESIGN.md) | 记录基线的设计目标、算法与局限 |
| [experiments/INDEX.md](experiments/INDEX.md) | 按版本查看评测摘要 |
| [config.json](experiments/versions/v001_graph/runs/v001_graph__my_optimizer__cases_0-49-99__20261121_001557_673554_seed20261011/config.json) | 三例评测的参数和数据、代码、权重指纹 |
| [summary.json](experiments/versions/v001_graph/runs/v001_graph__my_optimizer__cases_0-49-99__20261121_001557_673554_seed20261011/summary.json) | 三例的可行性、成本和耗时 |
| [diagnostics.json](experiments/versions/v001_graph/runs/v001_graph__my_optimizer__cases_0-49-99__20261121_001557_673554_seed20261011/diagnostics.json) | 三例的线长、面积及约束违反情况 |

训练数据、权重和评测的完整输出生成于本地。

| 文件 | 职责 |
|---|---|
| `data/worker_26/layouts_5488.th` | FloorSet-Lite 原始训练分片 |
| `experiments/versions/v001_graph/checkpoints/model.pt` | 当前图网络的权重 |
| `experiments/versions/v001_graph/checkpoints/model.training.json` | 分片和权重指纹、训练配置及每轮损失 |
| `runs/<运行名>/solutions.json` | 按官方格式保存的矩形坐标 |
| `runs/<运行名>/result.json` | 官方评测器的完整结果 |
| `runs/<运行名>/rescore.json` | 从保存的坐标重新计算的官方分数 |
| `runs/<运行名>/run.log` | 求解与评测的终端日志 |

## 实现

1. 训练脚本读取本地 `data/worker_26/layouts_5488.th`，数据版本固定为 `7dc7c1b`，分片字节用 SHA-256 校验。该分片有 112 个完整布局，每例 73 模块。默认使用索引 0 至 31。训练使用官方 `fp_sol` 的 `(w,h,x,y)` 提取中心，只把固定模块尺寸和预放置模块几何开放给模型。
2. `input.py` 的 `graph_inputs()` 提取归一化面积、已知几何、约束标志、边界位和连线特征。模块间连线权重用于两层邻居聚合，引脚连线压缩为加权引脚中心。中心坐标除以总目标面积的平方根。Grouping 和 MIB 组关系留待下一版。
3. `model.py` 的 `CenterModel` 有两层消息传递，每块输出二维中心。Adam 用可移动模块的 Smooth L1 中心误差更新参数。基线以 2 个 CPU 线程训练 8 轮，共 256 次更新，训练损失由 0.049258 降至 0.002008。
4. `my_optimizer.py` 的 `solve()` 接收官方约束并调用模型。`output.py` 将预测中心乘回坐标尺度，再让 `legalize.py` 按面积从大到小为每块扫描空位。固定模块沿用给定宽高，预放置块保留原矩形，自由模块取等面积正方形。第一阶段返回按原模块编号排列的 `(x, y, w, h)`。

原始训练分片来自 [IntelLabs/FloorSet 数据仓库](https://huggingface.co/datasets/IntelLabs/FloorSet/tree/7dc7c1bec07bcae583a274f5ed95e5be399cb8db)。

## 扩展方向

| 研究问题 | 从哪里改 |
|---|---|
| 能否跨更多规模泛化 | `train.py` 的数据读取与划分。增加多规模训练分片，另留评估样本 |
| 约束关系是否带来收益 | `input.py` 和 `model.py`。分别引入 Grouping、MIB 组内消息 |
| 如何学习可变形模块 | 在 `model.py` 增加宽高比预测头，在 `output.py` 解码，并在 `legalize.py` 处理共同尺寸 |
| 如何改善合法化后的布局质量 | 修改 `legalize.py` 的放置策略，记录预测中心与实际落位的偏差 |

初始布局将作为[布局改进阶段](../layout_refinement/README.md)的输入。

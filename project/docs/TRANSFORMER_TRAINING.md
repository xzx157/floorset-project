# Constraint Transformer 训练与验证

当前部署为 `project/ml/initial_placement/experiments/versions/v005_neural_physics/`，沿用原训练的内部最佳权重，本轮没有新增梯度训练。第一阶段独立完成官方约束到合法矩形的映射，第二阶段尚未接入。

## 训练与验证结果

| 项目 | 实测结果 |
|---|---|
| GPU | 单张 NVIDIA A100 80GB PCIe |
| 参数量 | 54,829,419 |
| 原始数据 | 600 分片、67,200 个完整布局，21～120 模块 |
| 训练 / 原内部留出 | 56,000 / 11,200 个布局，原分片级划分 |
| 当前干净内部留出 | 10,752 例，已排除 448 个共享参考布局 |
| 每轮内部验证 | 固定 2,048 个留出布局 |
| 完成轮数 | 10；第 11 轮因完整验证达到目标而停止 |
| 最终部署 | 第 10 轮，按原内部留出损失选择 |
| 第 10 轮原内部损失 | 0.0689967424，历史固定子集指标 |
| 第 10 轮干净内部损失 | 0.0711204741，完整 10,752 例复核 |
| 训练批大小 / 精度 | 128 / BF16，几何损失 FP32 |
| 峰值 allocated 显存 | 约 29.47 GiB，缓存保留显存更高 |
| A100 官方本地验证 | **1.0990497046**，100/100 硬合法且非负，重评分一致 |
| Alpha 历史官方时间参考估分 | **0.7794858204**，不是组织方榜单成绩 |
| A100 推理总求解时间 | 58.22 秒，包含 CPU 全部优化与合法化 |
| 旧 v003 第 9 轮 CPU 本地验证 | 1.8420198377，100/100 可行 |
| 传统 GroupFlow 官方验证 | 3.8104346896，100/100 可行 |

完整验证使用官方原始 100 例，未缩小模块规模。本地官方运行时间因子为 1，实际耗时另行报告；该分数不代表含远程运行时间惩罚的比赛排名。CPU 与 GPU 数值差异会改变少量离散候选选择，正式归档以 A100 得分为准。

旧 v003 曾用公开验证调合法化与选择第 9 轮。本轮 v004 开发使用内部原始分片，冻结后才验收公开集，权重按原内部留出损失选择第 10 轮。继承的历史调参限制仍保留，尚无隐藏测试结论。旧 v003 第 2 轮权重配其最终合法化的 CPU 完整得分为 2.196847，第 9 轮为 1.842020；比较仍包含验证选择因素。

## 网络与约束

12 层关系偏置编码器、4 层模块查询解码器，维度 512、8 个头、前馈维度 2048。24 维特征表示模块、引脚、MIB 组、Grouping 组及全局 token，5 类关系通道进入注意力偏置。模块查询读取整个实例，预测中心、共享形状、两两分离方向及组内接触。

| 条件 | 网络与训练 | 输出与合法化 |
|---|---|---|
| 面积 | 归一化目标面积 | 按面积及宽高比恢复尺寸，调形保持面积 |
| 固定形状 | 标志和已知宽高 | 恢复精确宽高，禁止调形 |
| 预放置 | 标志与允许公开的全部几何 | 恢复原矩形，禁止移动 |
| MIB | 组 token、成员关系、共享形状头 | 面积容差兼容时共享实际宽高；冲突保留硬约束 |
| Grouping | 组 token、成员关系和接触监督 | 接触树投影与连通分量修复 |
| Boundary | 四方向边界位和边界损失 | 真实外接框的边界角色投影；冲突保留软违例 |
| 连线 / 引脚 | 加权关系和引脚 token | 线长损失和候选质量代理 |

监督包含中心 Smooth L1、对数宽高比、方向交叉熵和接触 BCE。前 3 轮以监督为主，随后逐步加入线长、外接框、重叠、边界、组内接触与位移目标，第 8 轮达到完整几何权重。四步可微分离松弛提供位移训练信号，其投影目标停止梯度；**推理端 OSQP/Clarabel 均未参与反向传播**。

当前推理用网络预测初始化中心与共享形状，Numba 解析梯度连续优化后由 Clarabel 锥规划联合调整位置与尺寸；硬约束验证、非负输出及分组接触修复在本阶段完成。细节见 [v005 DESIGN](../ml/initial_placement/experiments/versions/v005_neural_physics/DESIGN.md)。

## 数据与划分

IntelLabs/FloorSet 数据固定修订为 `7dc7c1bec07bcae583a274f5ed95e5be399cb8db`。下载器保留原始七字段分片，每个规模取 6 个完整分片，记录来源及逐分片 SHA-256。

原划分按分片哈希留出，每规模剩余 5 个分片训练。样本审计发现不同文件仍可共享参考几何，当前加载器排除 448 个内部样本，保留 10,752 例干净验证，训练仍为 56,000 例。自由参考位置只用于监督，输入仅开放固定形状与预放置所需几何。公开验证未进入训练 DataLoader。[数据协议](DATA_PROTOCOL.md)

## 服务器目录与文件介绍

课程根目录为当前远程账户的 `$HOME/芯片设计自动化/`。除既有系统依赖外，项目源码、数据、权重、环境、日志及缓存位于这里。

| 相对课程根目录的文件 | 内容 |
|---|---|
| `floorset-project/project/ml/initial_placement/data/transformer/manifest.json` | 600 分片来源及哈希 |
| 同数据目录 `worker_*/layouts_*.th` | 原始七字段分片 |
| `floorset-project/project/ml/initial_placement/experiments/versions/v005_neural_physics/checkpoints/model.pt` | 最终第 10 轮权重 |
| `versions/v004_compact/checkpoints/model.training.json` | 原训练完整记录；v005 沿用同一权重 |
| 同版本 `MODEL.json` | 提交 Git 的精简训练记录与验收信息 |
| 同版本 `runs/<运行名>/config.json` | 命令、数据、代码和权重指纹 |
| 同运行目录 `summary.json`、`diagnostics.json` | 得分及逐例约束统计 |
| 同运行目录 `solutions.json`、`result.json`、`rescore.json`、`run.log` | 坐标、官方结果、重评分与日志 |
| `logs/train-transformer.log` | 正式训练过程 |
| `logs/evaluate-final-a100.log` | 最终 A100 全量验证 |
| `logs/runtime-compatibility.json` | 训练输入与修复后输入的兼容性审计 |
| `artifacts/transformer-training-source.tar.gz` | 训练时真实源码快照 |
| `artifacts/training-resume/manifest.json` | 第 10 轮恢复状态、源码指纹和恢复命令 |
| `artifacts/training-resume/checkpoints/model.pt`、`last.pt`、`model.training.json` | 原训练最佳权重、优化器状态与记录 |
| `artifacts/training-resume/source/project/ml/initial_placement/train_transformer.py` | 与原检查点指纹一致的训练入口 |
| `.venv/bin/python` | 项目解释器：Python 3.10、PyTorch 2.1.0 + CUDA 12.1 |

缓存位于 `cache/`。恢复材料与部署权重分开，避免把第 10 轮恢复状态误当作第 10 轮部署状态。

训练时修复过推理空引脚分支。全部 67,200 个训练样本均非空引脚，审计确认代表性编码张量逐项相同。原训练与部署源码哈希分别记录；恢复原训练应使用保留的原始源码。当前训练入口支持 `--version`，已完成 CPU 新训练及断点恢复集成检查。

## 验证当前部署

从服务器仓库根目录运行，只暴露一张 GPU。实际分配 UUID 记录在当前版本 `INITIALIZATION.json`；由服务器资源安排替换。

```bash
export CUDA_VISIBLE_DEVICES=<单张A100的UUID>
export FLOORSET_DEVICE=cuda:0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PYTHON="$HOME/芯片设计自动化/.venv/bin/python"
"$PYTHON" -B -m unittest discover -s project/tests -v
"$PYTHON" -B project/scripts/test_optimizer.py \
  --optimizer project/ml/initial_placement/experiments/versions/v005_neural_physics/my_optimizer.py \
  --all --threads 2 --require-feasible
```

`FLOORSET_DEVICE=cpu` 使用 CPU 推理。全部 33 项测试已通过。Git 不包含约 210 MiB 的权重，新部署须取得匹配的 `model.pt`。

## 训练新版本与恢复

已归档源码及默认权重不可覆盖。新建版本，复制当前 Python 文件、DESIGN 和 PROXY_CALIBRATION.json；校准文件需要时在训练数据上重新生成，不复制旧运行和权重。

```bash
export CUDA_VISIBLE_DEVICES=<单张A100的UUID>
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
PYTHON="$HOME/芯片设计自动化/.venv/bin/python"
"$PYTHON" -B project/ml/initial_placement/fetch_transformer_data.py --mirror --shards-per-scale 6
"$PYTHON" -B project/scripts/audit_data_split.py \
  --output project/ml/initial_placement/data/transformer/split_audit.json
"$PYTHON" -u -B project/ml/initial_placement/train_transformer.py \
  --version <新版本名> --epochs 12 --batch-size 128 --workers 8 --threads 8
```

AdamW 最大学习率 `2e-4`，预热与余弦衰减，梯度范数限制 1。内部损失连续 3 轮无改善且至少完成 8 轮时早停。默认按内部验证选择权重；旧 v003 曾按公开验证进一步选择第 9 轮；当前 v005 沿用在完整干净内部集复核最佳的第 10 轮，记录中区分选择来源。

恢复同一次新训练使用相同命令追加 `--resume`，要求 `model.pt`、`last.pt` 与源码指纹匹配。原正式训练恢复命令见课程目录 `artifacts/training-resume/manifest.json`。改变总轮数会改变学习率计划，不等同于逐位复现原训练。

CPU 集成检查须使用独立输出目录：

```bash
"$PYTHON" -B project/ml/initial_placement/train_transformer.py \
  --version v004_compact --small --cpu --train-limit 8 --validation-limit 8 \
  --epochs 1 --batch-size 4 --workers 0 --threads 2 --output <独立的新输出目录>
```

随后将 `--epochs` 改为 `2` 并追加 `--resume`。这只检查流程，不报告正式精度。

源码职责见 [第一阶段 README](../ml/initial_placement/README.md)，依赖见 [environment-a100.txt](environment-a100.txt)，官方口径见 [GUIDE](../GUIDE.md)。

## 本轮加速与验收

v005 引入编译解析梯度、共享形状锥约束、传递边约简、稀疏连线算子缓存和自适应多初值，公开集保持原始输入。官方本地分 1.099050、Alpha 官方历史时间参考估分 0.779486，solve 合计 58.22 秒，全部硬合法且非负。依赖新增 Numba 0.57.1、llvmlite 0.40.1、Clarabel 0.9.0，已在课程 Python 3.10 环境验证；比赛新版 Python 环境需另做兼容打包验证。

旧 v004 有 97 例负坐标，其历史“100/100 可行”只指本地检查器。完整各项指标见 [RESULTS](../ml/initial_placement/experiments/versions/v005_neural_physics/RESULTS.md)。新训练须确认有效 `split_audit.json`；原恢复源码用于追溯，正式新训练使用当前干净划分。[审计详情](DATA_PROTOCOL.md)

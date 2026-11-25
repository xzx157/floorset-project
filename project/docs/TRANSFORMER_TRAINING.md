# Transformer 训练来源与复现

当前部署为 `v020_refined_reference`，沿用原第10轮Transformer权重。第一阶段独立完成官方约束到矩形输出，第二阶段尚未接入。主网络不新增梯度；当前质量改善来自高精度锥QP、共享形状搜索和仅训练集拟合的双参考代理。

## 神经网络与原训练

| 项目 | 记录 |
|---|---|
| 参数 / 架构 | 54,829,419；512维、8头、12层关系编码器和4层模块查询解码器 |
| GPU | 单张A100 80GB PCIe |
| 原始数据 | 固定IntelLabs/FloorSet修订7dc7c1bec07bcae583a274f5ed95e5be399cb8db；600分片、67,200布局 |
| 训练集 / 原内部验证集 | 56,000 / 11,200 |
| 当前干净内部验证 | 10,752，排除448个共享参考布局 |
| 原每轮内部检查 | 固定2,048例；历史指标受共享几何影响 |
| 完成轮数 | 10；第11轮历史训练在此前达到目标后中止 |
| 当前权重 | 原第10轮，完整干净内部集复核仍优于第9轮 |
| 完整干净内部损失 | 第9轮0.0713449970，第10轮0.0711204741 |
| 原第10轮固定子集损失 | 0.0689967424，不能与干净全量损失直接比较 |
| 批大小 / 精度 | 128 / BF16；几何损失FP32 |
| 峰值allocated显存 | 约29.47GiB，缓存保留显存更高 |
| v020公开本地 / Alpha参考 | 1.04254156 / 0.73926650，100例硬合法且非负 |
| 完整solve | 95.56秒，不含初始化 |

24维特征描述模块、引脚、MIB/Grouping组与全局token，5类关系进入注意力偏置。预测中心、共享形状、方向及接触。固定尺寸与预放置只开放官方允许几何；自由参考坐标只作训练标签。当前方向头主要保留接口，实际分离以几何选择为主。

训练损失含中心Smooth L1、对数宽高比、方向交叉熵、接触BCE；前三轮监督为主，随后加入线长、外框、重叠、边界、组接触和位移，第8轮达到完整几何权重。四步可微松弛提供位移信号；推理的OSQP/Clarabel不参与反向传播。

原训练分片按哈希划分，当前必须绑定有效split_audit.json。公开从未进入梯度；旧v003公开调参、原共享几何及长期跨版本选择偏差保留，详见 [DATA_PROTOCOL.md](DATA_PROTOCOL.md)。

## 服务器文件介绍

课程根目录为当前账户 `$HOME/芯片设计自动化/`；源码、数据、权重、环境、日志和项目缓存统一在其下。

| 相对课程目录的文件 | 内容 |
|---|---|
| `floorset-project/project/ml/initial_placement/data/transformer/manifest.json`、`worker_*/layouts_*.th` | 原始七字段分片和来源哈希 |
| 同数据目录 `split_audit.json` | 共享几何排除及公开精确重复检查 |
| `floorset-project/project/ml/initial_placement/experiments/versions/v020_refined_reference/checkpoints/model.pt` | 当前原第10轮权重 |
| `.../v004_compact/checkpoints/model.training.json` | 原训练完整记录 |
| 当前版本 `MODEL.json`、`DESIGN.md`、`RESULTS.md` | 冻结来源、算法和完整验收 |
| 当前版本 `runs/<运行名>/config.json`、`summary.json`、`diagnostics.json` | 配置指纹、结果和逐例诊断 |
| 同运行目录 `solutions.json`、`result.json`、`rescore.json`、`run.log` | 原坐标、完整评测、重评分和日志 |
| `artifacts/transformer-training-source.tar.gz` | 原训练实际源码快照 |
| `artifacts/training-resume/manifest.json` | 原第10轮恢复状态、指纹和命令 |
| 同恢复目录 `source/.../train_transformer.py`、`checkpoints/model.pt`、`last.pt`、`model.training.json` | 匹配原检查点的代码、权重、优化器与记录 |
| `logs/v020-public100.log`、`logs/v020-tests.log` | 本次正式验收与60项测试 |
| `.venv/bin/python` | 课程Python3.10、PyTorch2.1.0+CUDA12.1解释器 |

恢复原训练使用其保存源码；新训练使用当前加载器与干净划分。原训练修复过推理空引脚分支，代表性训练编码兼容性已审计；恢复来源不与当前部署代码混淆。

## 单A100复现

依赖见 [environment-a100.txt](environment-a100.txt)。只暴露一张已分配GPU，UUID见当前 PROFILE.json；所有命令从服务器仓库根目录运行：

```bash
COURSE_DIR="$HOME/芯片设计自动化"
export CUDA_VISIBLE_DEVICES=<已分配A100的UUID>
export FLOORSET_DEVICE=cuda:0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$COURSE_DIR/cache" TORCH_HOME="$COURSE_DIR/cache/torch"
export CUDA_CACHE_PATH="$COURSE_DIR/cache/cuda" MPLCONFIGDIR="$COURSE_DIR/cache/matplotlib"
export NUMBA_CACHE_DIR="$COURSE_DIR/cache/numba" TMPDIR="$COURSE_DIR/tmp"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH"
PYTHON="$COURSE_DIR/.venv/bin/python"
"$PYTHON" -B -m unittest discover -s project/tests -v
"$PYTHON" -B project/scripts/test_optimizer.py \
  --optimizer project/ml/initial_placement/experiments/versions/v020_refined_reference/my_optimizer.py \
  --all --threads 2 --require-feasible
```

60项测试已通过。Git不包含约210MiB的神经权重，新部署须取得匹配SHA的model.pt。`FLOORSET_DEVICE=cpu`可选择CPU，但本次成绩来自A100。Numba/OSQP/Clarabel已在课程Python3.10验证，比赛新版Python打包兼容性另验。

## 新训练与恢复

已有归档源码、校准和权重不覆盖。新建版本，复制当前Python、DESIGN和PROXY_CALIBRATION.json，保留输入/模型/输出分文件；不复制旧runs或默认权重。

```bash
"$PYTHON" -B project/ml/initial_placement/fetch_transformer_data.py --mirror --shards-per-scale 6
"$PYTHON" -B project/scripts/audit_data_split.py \
  --output project/ml/initial_placement/data/transformer/split_audit.json
"$PYTHON" -u -B project/ml/initial_placement/train_transformer.py \
  --version <新版本名> --epochs 12 --batch-size 128 --workers 8 --threads 8
```

已有有效审计清单可复用，工具不覆盖旧报告；manifest改变后先归档再重审。AdamW最大学习率2e-4，预热/余弦衰减，梯度范数1；至少8轮、内部损失连续3轮不改善才早停。新权重只按干净内部验证选择。

相同训练追加`--resume`要求权重、last.pt及源指纹匹配；改变总轮数会改变学习率计划。CPU流程检查用新版本及独立输出：`--small --cpu --train-limit 8 --validation-limit 8 --epochs 1 --batch-size 4 --workers 0 --threads 2 --output <新目录>`，不报告正式精度。

## 已归档的成本代理实验

v007另外用500个训练分片各6例、共3000例拟合16维标准化岭回归，原Transformer保持eval/inference_mode。1024个干净内部例仅计算误差，验证对数RMSE0.021404，固定系数为0.090292，代理平均相对误差1.4021%。

该代理/预算/几何组合的公开参考分0.791360未优于v005，v007没有被采用。后续v020另做高精度QP与双训练代理组合，整体对照不能把v007的回退归因单一组件。权重和数据来源记录保留，以便继续研究。

| 文件 | 内容 |
|---|---|
| [fit_reference_proxy.py](https://github.com/xzx157/floorset-project/blob/7a446fa/project/scripts/fit_reference_proxy.py) | 只用训练分片拟合，内部验证集用于报告误差 |
| [v007 proxy.py](https://github.com/xzx157/floorset-project/blob/7a446fa/project/ml/initial_placement/experiments/versions/v007_budget_proxy/proxy.py) | 输入与网络初值特征及线长参考预测 |
| [v007 PROXY_CALIBRATION.json](https://github.com/xzx157/floorset-project/blob/7a446fa/project/ml/initial_placement/experiments/versions/v007_budget_proxy/PROXY_CALIBRATION.json) | 标准化、系数、训练/验证选择哈希和误差 |

复现使用`fit_reference_proxy.py --version <含proxy.py和匹配权重的新版本> --output <project内新文件>`。任何新校准只部署到未归档版本，不能改动已测版本。完整评分与时间见 [TIMING_AND_SCORING.md](https://github.com/xzx157/floorset-project/blob/7a446fa/project/docs/TIMING_AND_SCORING.md)。


## 当前双参考代理复现

[fit_quality_proxies.py](../scripts/fit_quality_proxies.py)固定原Transformer，只拟合两个16维岭回归，不反向传播。3000训练布局拟合、1024干净内部布局只验证。线长验证相对MAE1.4021%，面积0.4105%。代码和原结果见当前版本PROXY_CALIBRATION.json与INTERNAL_EVIDENCE.json。

在上述单GPU课程环境中，使用新的输出路径复核，不能覆盖归档校准：

```bash
"$PYTHON" -B project/scripts/fit_quality_proxies.py --version v020_refined_reference \
  --output project/ml/initial_placement/experiments/benchmarks/refit-quality-proxies.json
```

当前完整验证为60项检查。highspy==1.12.0仅用于未采用的v013 MILP研究，安装在课程虚拟环境，无全局环境修改；正式v020不依赖它。完整正式solve计时95.56秒，独立构造7.63秒，分阶段审计不替代完整时间。[研究选择与失败记录](FINAL_REPORT.md)

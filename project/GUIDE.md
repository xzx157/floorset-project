# 运行与复现

所有命令从仓库根目录执行。原官方源码和公开输入保持原样，项目实现位于project/。设计与结果见[最终说明](docs/FINAL_REPORT.md)。

## 环境与权重

最终版本在Linux、Python3.10、单A10080GB、PyTorch2.1+CUDA12.1上验证。当前 v156 复用已验证的 v057 基础环境，并独立加载Clarabel0.11.1；基础依赖见[environment-a100-v057.txt](docs/environment-a100-v057.txt)，旧 v020 环境记录仍保留于 environment-a100.txt。Windows CPU清单只用于传统对照，不代表最终版在Windows上的完整验收。

最终权重通过[GitHub Release](https://github.com/xzx157/floorset-project/releases/tag/v020-checkpoint)提供，不进入普通Git文件历史，下载和校验见[checkpoint说明](ml/initial_placement/experiments/versions/v020_refined_reference/CHECKPOINT.md)。服务器文件为当前账户课程目录下floorset-project/project/ml/initial_placement/experiments/versions/v020_refined_reference/checkpoints/model.pt；SHA-256为eace4c2dc2c0c8a4d35ee963f998f023dd473324d460ed7d78315d9243af4b27。独立运行需将匹配权重放入同一相对位置；只克隆代码不足以直接推理。原训练来源和恢复材料保存在课程reproducibility/training-resume/，不作为Git发行内容。

```bash
COURSE_DIR="$HOME/芯片设计自动化"
PYTHON="$COURSE_DIR/.venv/bin/python"
export CUDA_VISIBLE_DEVICES=<已分配的单张GPU的UUID>
export FLOORSET_DEVICE=cuda:0
# hina 已有隔离的官方依赖；新机器使用独立环境安装 environment-a100-v057.txt。
export PYTHONPATH="$COURSE_DIR/environments/a100-official-deps"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export XDG_CACHE_HOME="$COURSE_DIR/cache" TORCH_HOME="$COURSE_DIR/cache/torch"
export CUDA_CACHE_PATH="$COURSE_DIR/cache/cuda" MPLCONFIGDIR="$COURSE_DIR/cache/matplotlib"
export NUMBA_CACHE_DIR="$COURSE_DIR/cache/numba" TMPDIR="$COURSE_DIR/tmp"
```

Windows CPU 本地测试环境可用以下命令安装。

```powershell
python -m venv project/.venv
$python = '.\project\.venv\Scripts\python.exe'
& $python -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r project/docs/environment-windows-cpu.txt
& $python -m pip check
```

库与模型初始化不计solve，全部候选和合法化计入实际solve。公开100例数据应位于原仓库根目录LiteTensorDataTest/config_21..120，保持原始尺寸和约束。

## 评测与已保存结果

v156入口先依照下文“本轮完整复现”安装独立0.11.1后端，再运行这里的单次官方命令。

```bash
"$PYTHON" -B -m unittest discover -s project/tests -v
"$PYTHON" -B project/scripts/test_optimizer.py \
  --optimizer project/ml/initial_placement/experiments/versions/v156_cached_position/my_optimizer.py \
  --case-ids 0 49 99 --require-feasible
```

完整100例使用--all替代--case-ids。每次生成新的runs目录，不覆盖原验收。评测自动保存配置、摘要、诊断和原坐标重评分。原历史成绩不因复跑而替换；旧 v057/v050 对照保留于 project/model_test/acceleration/；历史v57/v73/v93记录位于project/model_test/loop_opt/；历史v57/v73/v124的35秒验收见project/model_test/target35/README.md；当前v57/v124/v156三轮900次、21.193秒与完整复现见project/model_test/speed_floor/README.md。

score_report.py可从已有summary.json及同目录diagnostics.json、solutions.json重算Alpha参考分，使用--summary和新的--output目录。官方本地R=1与历史Alpha分分别报告，参考分不是组织方榜单成绩。最终时间情景由 model_test/timing_reference/score_scenarios.py 重算，主情景将 Alpha 分母乘0.261023，不能把估算写成真实隐藏测试分。

## 数据、训练与代理

fetch_transformer_data.py下载固定原始分片，audit_data_split.py生成与manifest绑定的共享几何排除清单。transformer_dataset.py仅开放允许已知几何，并屏蔽448个共享参考内部样本。

新训练必须先创建新版本，不能覆盖v020冻结权重。train_transformer.py提供单GPU训练和恢复，默认完整Transformer；传--version <新版本>。原主网络训练56,000例，干净内部验证10,752例。恢复历史训练需使用reproducibility/training-resume/内匹配的源码、配置和last.pt，不应将新加载器直接混入旧恢复状态。

fit_quality_proxies.py固定原Transformer，3000训练例拟合双参考回归、1024内部例只验证。复核可传--version v020_refined_reference --output <project下新的JSON路径>，不得将重拟合参数覆盖回原冻结校准。公开验证禁止进入训练或参数拟合。

## 文件介绍

| 文件 | 用途 |
|---|---|
| ml/initial_placement/SELECTED.json | 当前推荐 v156 的入口、共享权重与固定5%/总体Cost采用条件 |
| docs/environment-a100-v057.txt | v057 A100 实测依赖版本 |
| model_test/run_acceleration_a100.py | 同机三轮完整配对与资源监控 |
| model_test/summarize_acceleration.py | 600例质量和五种时间情景独立复算 |
| model_test/timing_reference/score_scenarios.py | 根据明确假设重算最终时间情景 |
| scripts/test_optimizer.py | 官方完整求解、计时、诊断和坐标重评分 |
| scripts/experiment_store.py | 版本指纹、运行保存和索引 |
| scripts/score_report.py | 原公式与固定Alpha时间重算 |
| scripts/audit_data_split.py | 样本重合审计与清单绑定 |
| scripts/fit_quality_proxies.py | 两个训练代理的可复现拟合 |
| ml/initial_placement/train_transformer.py | 新神经训练与恢复 |
| ml/initial_placement/transformer_dataset.py | 审计后的数据加载 |
| docs/evidence/DATA_AUDIT.json | 原数据审计摘要 |
| docs/evidence/CLEAN_SELECTION.json | 原检查点复核摘要 |

临时传输包不作为发行内容；当前可复现驱动和全部失败证据在 model_test/speed_floor；历史循环保存在 model_test/loop_opt，历史提交7a446fa仍可追溯早期研究过程。保存的MODEL/config内历史路径和指纹按验收当时保留，不能将当前文件整理后的提交伪装成历史评测提交。

## 第二阶段环境

第二阶段协作入口及命令见[第二阶段README](ml/layout_refinement/README.md)，其LP后端要求SciPy>=1.11.4，固定依赖见[requirements-geometry.txt](ml/layout_refinement/requirements-geometry.txt)。应独立建环境，不要覆盖第一阶段历史评分所用的SciPy1.8环境。整合后的160项检查使用临时隔离SciPy1.11.4验证，正式旧成绩未重测。

## 本轮完整复现

当前v156需要另装Clarabel0.11.1到课程目录独立target，原0.9保持：

```bash
"$PYTHON" -m pip install --no-deps --target "$COURSE_DIR/environments/clarabel-011" -r project/model_test/target35/environment-clarabel011.txt
export FLOORSET_CLARABEL011_PATH="$COURSE_DIR/environments/clarabel-011/clarabel"
"$PYTHON" -B project/model_test/target35/check_backend.py --output project/model_test/speed_floor/<新环境记录>.json
"$PYTHON" -B project/model_test/speed_floor/run_a100.py --backend-env project/model_test/speed_floor/<新环境记录>.json --batch <新名>
"$PYTHON" -B project/model_test/speed_floor/summarize.py --batch <相同名>
"$PYTHON" -B project/model_test/speed_floor/init_audit.py --output project/model_test/speed_floor/a100/<相同名>/initialization.json
```

首次单独调用本页上方官方入口前也要安装新后端。实际采用结果由SELECTED.json及批次ADOPTION.json指明，SELECTION.json只记录公开前候选。不得覆盖旧批次和原环境记录。各文件职责、接口与全部结果见model_test/speed_floor/README.md。

## 当前21秒版完整复现

[新批次运行、源/数据/权重冻结和独立重算](model_test/speed_floor/README.md)。v156使用相同独立Clarabel后端及SciPy1.11.4直接驱动。设置NUMBA_CACHE_DIR以复用本机原生核；首次缺失时正常编译。首次编译21.75秒与后续新进程构造约5秒分开报告，不把构造时间计入官方solve。

文件说明：`model_test/speed_floor/run_a100.py`完整三轮900次；`summarize.py`独立复算；`init_audit.py`初始化单列；`cache_audit.py`首次与后续缓存审计；`check_driver.py`ABI对照；`SELECTION.json`公开前冻结候选；`a100/speed_floor_20261204_165800/RESULTS.md`完整报告与逐文件导航。

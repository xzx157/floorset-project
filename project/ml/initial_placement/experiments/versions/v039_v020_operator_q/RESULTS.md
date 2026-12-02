# v039 冻结策略迁移结果

按 `origin/main` 提交 `c1acab1` 提供的方法安装了 v020 的原第 10 轮权重。文件为 219,389,084 字节，SHA-256 与 v020 的原始验收记录一致。v039 在 CPU 上运行 v020，再用原先在 GroupFlow 初值上训练的 v048 策略精修。[Release](https://github.com/xzx157/floorset-project/releases/tag/v020-checkpoint) · [冻结记录](SELECTION.json)

## 内部同初值对照

在受审计内部验证集的 21、40、60、80、101、120 模块各选两题。每题只求解一次 v020，原始坐标和精修结果分别评估官方本地 R=1 Cost。两版均 12/12 合法。

| 方法 | 加权 Cost ↓ | 普通均值 ↓ |
|---|---:|---:|
| v020 直出 | 1.167300060 | 1.257463991 |
| v020 + v048 | 1.167288663 | 1.257133061 |

逐题 3 胜、9 平，加权改善约 0.001%。精修改变了 5 题的坐标，101 和 120 模块的四题均持平。初值合计 11.895 秒，精修追加 1.268 秒，模型与求解器初始化另计 5.619 秒。[配对报告](runs/paired_20261125_215114/internal_summary.json)

## 官方公开验证入口验收

冻结后在同一台 CPU、两线程、种子 20261011 的条件下分别运行 v020 和 v039。公开集第 0、49、99 题均通过硬合法性及坐标重评分，两版的坐标均非负。

| 方法 | 0 号 Cost | 49 号 Cost | 99 号 Cost | 加权 Cost ↓ | 完整 solve 合计 |
|---|---:|---:|---:|---:|---:|
| v020 直出 | 1.036271 | 1.060589 | 1.033869 | 1.034277174 | 3.456 秒 |
| v039，v020 + v048 | 1.035515 | 1.060589 | 1.033869 | 1.034276978 | 3.765 秒 |

公开三题的加权分基本一致。精修改善主要出现在 21 模块题，三题中 120 模块题占绝大多数权重。v039 保留为迁移实验入口。两个公开运行各自执行全流程，精修的单独贡献以内部同初值对照为准。[v020 摘要](../v020_refined_reference/runs/v020_refined_reference__my_optimizer__cases_0-49-99__20261125_215239_262672_seed20261011/summary.json) · [v039 摘要](runs/v039_v020_operator_q__my_optimizer__cases_0-49-99__20261125_215254_870662_seed20261011/summary.json)

```powershell
$python = './project/.venv/Scripts/python.exe'
$v = 'project/ml/initial_placement/experiments/versions/v039_v020_operator_q'
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
$run = Get-Date -Format 'yyyyMMdd_HHmmss'
& $python -B -X utf8 -m project.ml.initial_placement.experiments.versions.v039_v020_operator_q.audit --output "$v/runs/paired_$run/internal_summary.json"
& $python -B -X utf8 project/scripts/test_optimizer.py --optimizer "$v/my_optimizer.py" --case-ids 0 49 99 --require-feasible
```

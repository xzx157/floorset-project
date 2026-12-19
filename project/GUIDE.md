# 运行 v160

本指南从仓库根目录执行，使用 Linux、Python 3.10、一张已分配的 A100 和 2 个 CPU 计算线程。已有两份权重即可运行，无需训练。验证集应保留在 `LiteTensorDataTest/config_21` 到 `config_120`，官方程序位于 `iccad2026contest/`。

## 1. 配置运行环境

在同一 Bash 会话中执行以下命令。若调度系统已分配可见 GPU，沿用分配结果。否则，将 `CUDA_VISIBLE_DEVICES` 设为分配到的单张卡。求解器通过逻辑编号 `cuda:0` 使用它。

```bash
set -euo pipefail
python3.10 -m venv project/.venv
PYTHON="$PWD/project/.venv/bin/python"
"$PYTHON" -m pip install -r project/docs/environment-a100-v160.txt
"$PYTHON" -m pip install --no-deps --target "$PWD/project/.venv/clarabel-011" \
  -r project/model_test/target35/environment-clarabel011.txt
"$PYTHON" -m pip check

export FLOORSET_CLARABEL011_PATH="$PWD/project/.venv/clarabel-011/clarabel"
export FLOORSET_DEVICE=cuda:0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export NUMBA_CACHE_DIR="$PWD/project/.venv/numba-cache"
mkdir -p "$NUMBA_CACHE_DIR"
"$PYTHON" -c 'import torch, clarabel; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), clarabel.__version__)'
```

[基础环境](docs/environment-a100-v160.txt) 包含 PyTorch 2.1.0、CUDA 12.1 运行时、SciPy 1.11.4 与 Clarabel 0.9.0。v160 的锥规划另从 `FLOORSET_CLARABEL011_PATH` 加载 Clarabel 0.11.1，使用 QDLDL 线性求解器。该路径应直接包含 `__init__.py`。首次运行可能需要额外的原生代码编译时间。

## 2. 安装并校验两份权重

[下载 Transformer 权重](https://github.com/xzx157/floorset-project/releases/tag/v020-checkpoint) 后，按[权重说明](ml/initial_placement/experiments/versions/v020_refined_reference/CHECKPOINT.md)放置 `model.pt`。也可使用有仓库访问权限的 GitHub CLI 执行以下下载命令。`larger12.npz` 随 Git 仓库提供。

```bash
MODEL_DIR=project/ml/initial_placement/experiments/versions/v020_refined_reference/checkpoints
mkdir -p "$MODEL_DIR"
gh release download v020-checkpoint --repo xzx157/floorset-project \
  --pattern model.pt --dir "$MODEL_DIR"
```

已有权重时跳过下载。以下检查直接读取[发布清单](ml/initial_placement/SELECTED.json)，核对运行入口、两个权重路径和 SHA-256。后续命令沿用这里设置的 `OPTIMIZER`。

```bash
OPTIMIZER=$("$PYTHON" -B - <<'PY'
import json
from pathlib import Path
from project.scripts.experiment_store import checkpoint_paths, sha256

release = json.loads(Path("project/ml/initial_placement/SELECTED.json").read_text())
entry = Path(release["optimizer"])
assert sha256(entry) == release["optimizer_sha256"]
paths = checkpoint_paths(entry.parent)
assert set(paths) == set(release["checkpoints"]) == {"stage_one", "stage_two"}
for role, asset in release["checkpoints"].items():
    assert paths[role] == Path(asset["path"]).resolve(), role
    assert sha256(paths[role]) == asset["sha256"], role
print(entry)
PY
)
printf '%s\n' "$OPTIMIZER"
```

## 3. 检查官方输入与输出

```bash
"$PYTHON" -B -X utf8 project/scripts/test_optimizer.py \
  --optimizer "$OPTIMIZER" --case-ids 0 49 99 --threads 2 --seed 20261011 \
  --require-feasible --no-snapshot
```

这三题分别有 21、70、120 个模块。命令检查接口、可行性和重评分。三题检查仅用于发现安装或输入错误，不能据此报告全量成绩。

## 4. 运行完整公开验证集

以下命令依次启动三个新进程，每轮保留 100 题的原始规模和约束，并复算含时估计。每次执行创建独立目录。

```bash
RESULTS=$(mktemp -d "$PWD/project/.tmp-v160-XXXXXXXX")
for i in 1 2 3; do
  ROUND="$RESULTS/round_$i"
  mkdir -p "$ROUND"
  "$PYTHON" -B -X utf8 project/scripts/test_optimizer.py \
    --optimizer "$OPTIMIZER" --all --threads 2 --seed 20261011 \
    --require-feasible --no-snapshot --export-dir "$ROUND/run"
  "$PYTHON" -B -X utf8 project/scripts/score_report.py \
    --summary "$ROUND/run/summary.json" --output "$ROUND/scores"
  "$PYTHON" -B -X utf8 project/model_test/timing_reference/score_scenarios.py \
    --summary "$ROUND/run/summary.json" --output "$ROUND/estimated_final"
done
printf '%s\n' "$RESULTS"
```

每轮先检查 `scores/score_breakdown.json` 的 `feasible` 和 `nonnegative_cases` 均为 100，并确认 `run/summary.json` 中各题的 `rescore_consistent` 均为真。

在每轮 `run/summary.json` 中读取 `total_score`，累加 `cases[].runtime_seconds` 得到 100 题完整求解秒数。主情景使用 `estimated_final/scenarios.json` 中的 `scores.primary_final_estimate.score`。三个指标分别取三轮算术平均。`wall_seconds` 还包含评测流程开销，不可作为 `solve` 合计时间。

[发布结果](model_test/README.md) 来自同卡轮换测量中的 v160 三轮。以上命令独立运行 v160，保留相同输入、预算和计分方式。机器负载、首次编译与墙钟预算均可能引入差异。

## 文件介绍

| 文件 | 内容 |
|---|---|
| [environment-a100-v160.txt](docs/environment-a100-v160.txt) | 基础 Python 依赖 |
| [environment-clarabel011.txt](model_test/target35/environment-clarabel011.txt) | 单独安装的锥规划后端 |
| [experiment_store.py](scripts/experiment_store.py) | 权重解析、文件指纹与实验记录 |
| [test_optimizer.py](scripts/test_optimizer.py) | 完整官方接口测试、计时和重评分 |
| [score_report.py](scripts/score_report.py) | 原始坐标非负检查和历史 Alpha 评分分解 |
| [score_scenarios.py](model_test/timing_reference/score_scenarios.py) | 使用同一份求解记录切换逐题时间基准 |
| `run/summary.json`、`run/diagnostics.json` | 本地分、用时、逐题线长、面积和违反情况 |
| `run/solutions.json`、`run/result.json`、`run/rescore.json` | 复跑时生成的矩形、原始评分与重评分 |
| `scores/score_breakdown.json`、`scores/per_case.csv` | 硬约束、非负坐标与逐题线长、面积及时间分解 |
| `estimated_final/scenarios.json`、`estimated_final/per_case.csv` | 各时间情景的总分及逐题计算值 |

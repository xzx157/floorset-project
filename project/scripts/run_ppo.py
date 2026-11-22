"""Run PPO training and evaluation, with a short report in the terminal."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
REFINEMENT = ROOT / "project/ml/layout_refinement"
INITIAL = ROOT / "project/ml/initial_placement"
V003 = "project.ml.layout_refinement.experiments.versions.v003_topology_ppo"
V004 = "project.ml.layout_refinement.experiments.versions.v004_floorset_training"


def run_stage(title, args, log, env):
    print(title, flush=True)
    command = [sys.executable, "-B", "-X", "utf8", *map(str, args)]
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"\n{title}\n{json.dumps(command, ensure_ascii=False)}\n")
        stream.flush()
        subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def run_demo(folder, log, env):
    checkpoint = folder / "checkpoints/demo.npz"
    report = folder / "validation.json"
    run_stage("检查预训练与微调接线", ["-m", "unittest", "project.tests.test_floorset_ppo_training"], log, env)
    run_stage("用合成数据训练", ["-m", f"{V003}.train", "--synthetic", "--blocks", 8,
              "--updates", 3, "--cases-per-update", 2, "--steps-per-episode", 4,
              "--episodes", 3, "--size-trials", 3, "--seed", 173, "--output", checkpoint], log, env)
    run_stage("评测三个规模的合成布局", ["-m", f"{V003}.validate", "--checkpoint", checkpoint,
              "--output", report], log, env)
    results = json.loads(report.read_text(encoding="utf-8"))
    lines = [
        "# PPO 演示结果",
        "",
        f"使用合成数据。{results['unit_tests']['run']} 项回归和 v004 的 5 项接线与扰动测试通过。",
        "",
        "| 模块数 | 布局 | 初值 → 推理代价 ↓ | 逐步 → 轮末 LP 次数 |",
        "|---:|---|---:|---:|",
    ]
    for case in results["cases"]:
        dense, sparse = case["dense"], case["sparse"]
        legality = "合法" if sparse["hard_legal"] else "不合法"
        lines.append(f"| {case['blocks']} | {legality} | {case['initial_cost']:.3f} → "
                     f"{sparse['best_cost']:.3f} | {dense['lp_calls']} → {sparse['lp_calls']} |")
    lines += ["", "代价越低越好。LP 次数用于比较两种评分频率。",
              "", "[逐例数据和耗时](validation.json) · [运行日志](run.log)"]
    return "\n".join(lines)


def run_floorset(folder, log, env, data):
    pretrain = folder / "checkpoints/pretrain.npz"
    finetune = folder / "checkpoints/finetune.npz"
    report = folder / "holdout.json"
    train = ["-m", f"{V004}.train", "--internal-data", data]
    run_stage("在 FloorSet-Lite 训练分片上预训练", train + [
        "--initial-source", "reference", "--seed", 173, "--output", pretrain,
    ], log, env)
    run_stage("从 v020 初值微调", train + [
        "--initial-source", "v020", "--init-checkpoint", pretrain,
        "--seed", 174, "--learning-rate", ".001", "--output", finetune,
    ], log, env)
    run_stage("比较 v020 和微调后的两阶段求解器", [
        "project/scripts/benchmark_holdout.py", "--versions", "v020_refined_reference", "v023_topology_ppo",
        "--per-scale", 1, "--keep-errors", "--output", report,
    ], log, dict(env, FLOORSET_RL_CHECKPOINT=str(finetune)))
    totals = json.loads(report.read_text(encoding="utf-8"))["aggregate"]
    before, after = totals["v020_refined_reference"], totals["v023_topology_ppo"]
    lines = [
        "# FloorSet-Lite 训练结果",
        "",
        f"完成预训练和微调，对 {after['cases']} 个干净内部留出布局做了成对评测。",
        "",
        "| 方法 | 合法布局 | 内部留出成本 ↓ | 完整求解总秒数 |",
        "|---|---:|---:|---:|",
    ]
    for label, stats in (("v020", before), ("v020 + PPO", after)):
        lines.append(f"| {label} | {stats['feasible']}/{stats['cases']} | "
                     f"{stats['weighted_cost']:.6f} | {stats['solve_seconds']:.3f} |")
    gain = before["weighted_cost"] - after["weighted_cost"]
    lines += ["", f"成本改善量为 {gain:+.6f}。正值表示成本下降。优先检查合法布局数。",
              "", "[逐例结果](holdout.json) · [微调权重](checkpoints/finetune.npz) · [运行日志](run.log)"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="一条命令训练并评测 PPO，结束后生成 summary.md。")
    parser.add_argument("mode", nargs="?", choices=("demo", "floorset"), default="demo",
                        help="demo 使用合成数据。floorset 使用课程训练分片和 v020 权重。")
    args = parser.parse_args()
    data = INITIAL / "data/transformer"
    if args.mode == "floorset":
        required = (data / "manifest.json", data / "split_audit.json",
                    INITIAL / "experiments/versions/v020_refined_reference/checkpoints/model.pt")
        missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
        if missing:
            parser.error("FloorSet 训练需要课程服务器上的这些文件\n  " + "\n  ".join(missing))
    try:
        from numpy.lib import NumpyVersion
        from scipy import __version__ as scipy_version
    except ImportError:
        parser.error("请用已安装 requirements-geometry.txt 的项目虚拟环境运行")
    if NumpyVersion(scipy_version) < "1.11.4":
        parser.error("PPO 的几何评分需要 SciPy 1.11.4 或更新版")

    benchmarks = REFINEMENT / "experiments/benchmarks"
    benchmarks.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=f"ppo-{args.mode}-", dir=benchmarks))
    log = folder / "run.log"
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    print(f"本次运行目录 {folder.relative_to(ROOT)}", flush=True)
    try:
        summary = run_demo(folder, log, env) if args.mode == "demo" else run_floorset(folder, log, env, data)
    except subprocess.CalledProcessError as exc:
        print(f"运行在当前步骤退出。错误详情见 {log}", file=sys.stderr)
        return exc.returncode
    destination = folder / "summary.md"
    destination.write_text(summary + "\n", encoding="utf-8")
    print(f"\n{summary}\n\n结果摘要 {destination}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

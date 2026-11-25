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
V051 = "project.ml.layout_refinement.experiments.versions.v051_v020_operator_q_finetune"


def run_stage(title, args, log, env):
    print(title, flush=True)
    command = [sys.executable, "-B", "-X", "utf8", *map(str, args)]
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"\n{title}\n{json.dumps(command, ensure_ascii=False)}\n")
        stream.flush()
        subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def validate_synthetic(checkpoint, folder, log, env):
    report = folder / "validation.json"
    run_stage("在三个合成布局上检查推理", ["-m", f"{V003}.validate", "--checkpoint", checkpoint,
              "--output", report], log, env)
    return json.loads(report.read_text(encoding="utf-8"))


def synthetic_summary(results, title, description, checkpoint):
    lines = [
        f"# {title}",
        "",
        description,
        "",
        f"以下是合成布局的推理检查。{results['unit_tests']['run']} 项回归测试通过。",
        "",
        "| 模块数 | 布局 | 初值 → 推理代理代价 ↓ | 逐步 → 轮末 LP 次数 |",
        "|---:|---|---:|---:|",
    ]
    for case in results["cases"]:
        dense, sparse = case["dense"], case["sparse"]
        legality = "合法" if sparse["hard_legal"] else "不合法"
        lines.append(f"| {case['blocks']} | {legality} | {case['initial_cost']:.3f} → "
                     f"{sparse['best_cost']:.3f} | {dense['lp_calls']} → {sparse['lp_calls']} |")
    lines += ["", "代理代价越低越好。LP 次数用于比较两种评分频率。",
              "", f"[权重](checkpoints/{checkpoint.name}) · [逐例数据和耗时](validation.json) · [运行日志](run.log)"]
    return "\n".join(lines)


def run_demo(folder, log, env):
    checkpoint = folder / "checkpoints/demo.npz"
    run_stage("检查预训练与微调接线", ["-m", "unittest", "project.tests.test_floorset_ppo_training"], log, env)
    run_stage("用合成数据训练", ["-m", f"{V003}.train", "--synthetic", "--blocks", 8,
              "--updates", 3, "--cases-per-update", 2, "--steps-per-episode", 4,
              "--episodes", 3, "--size-trials", 3, "--seed", 173, "--output", checkpoint], log, env)
    results = validate_synthetic(checkpoint, folder, log, env)
    return synthetic_summary(results, "PPO 演示结果", "训练使用合成数据。v004 的接线与扰动测试通过。", checkpoint)


def train_reference(folder, log, env, data):
    checkpoint = folder / "checkpoints/pretrain.npz"
    run_stage("在本机用 FloorSet-Lite 分片预训练", [
        "-m", f"{V004}.train", "--internal-data", data,
        "--initial-source", "reference", "--seed", 173, "--output", checkpoint,
    ], log, env)
    return checkpoint


def run_pretrain(folder, log, env, data):
    checkpoint = train_reference(folder, log, env, data)
    results = validate_synthetic(checkpoint, folder, log, env)
    history = results["checkpoint_metadata"]["history"]
    description = (f"本机使用官方 FloorSet-Lite 训练分片，完成 {len(history)} 次 PPO 更新，"
                   f"共采集 {sum(x['cases'] for x in history)} 条轨迹和 "
                   f"{sum(x['transitions'] for x in history)} 个交互步。")
    return synthetic_summary(results, "FloorSet-Lite 本机预训练结果", description, checkpoint)


def run_floorset(folder, log, env, data):
    pretrain = train_reference(folder, log, env, data)
    finetune = folder / "checkpoints/finetune.npz"
    report = folder / "holdout.json"
    run_stage("从 v020 初值微调", [
        "-m", f"{V004}.train", "--internal-data", data,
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
        f"完成预训练和微调，在内部验证集上对 {after['cases']} 个布局做了成对评测。",
        "",
        "| 方法 | 合法布局 | 内部验证成本 ↓ | 完整求解总秒数 |",
        "|---|---:|---:|---:|",
    ]
    for label, stats in (("v020", before), ("v020 + PPO", after)):
        lines.append(f"| {label} | {stats['feasible']}/{stats['cases']} | "
                     f"{stats['weighted_cost']:.6f} | {stats['solve_seconds']:.3f} |")
    gain = before["weighted_cost"] - after["weighted_cost"]
    lines += ["", f"成本改善量为 {gain:+.6f}。正值表示成本下降。优先检查合法布局数。",
              "", "[逐例结果](holdout.json) · [微调权重](checkpoints/finetune.npz) · [运行日志](run.log)"]
    return "\n".join(lines)


def run_operator_q(folder, log, env, data):
    checkpoint = folder / "checkpoints/v051"
    report = folder / "internal.json"
    run_stage("从当前 v048 operator-Q 权重做 v020 分布微调", [
        "-m", f"{V051}.train", "--data", data,
        "--per-scale", 2, "--iterations", 3, "--epochs", 20,
        "--seed", 2026112508, "--output", checkpoint,
    ], log, env)
    run_stage("比较 v020、v048 父策略和 v051 微调策略", [
        "-m", f"{V051}.audit", "--data", data,
        "--per-scale", 1, "--seed", 2026112509,
        "--model", checkpoint / "model.pt", "--output", report,
    ], log, env)
    results = json.loads(report.read_text(encoding="utf-8"))
    summary = results["summary"]
    lines = [
        "# v020 operator-Q 微调结果",
        "",
        f"本组在 {results['cases']} 个固定内部验证任务上比较同一 v020 初值。"
        "v051 的父权重是当前部署使用的 v048，不是早期 v004_reference。",
        "",
        "| 方法 | 加权 Cost ↓ | 合法 |",
        "|---|---:|---:|",
    ]
    for name, label in (("v020", "v020 直出"), ("parent", "v048 父策略"),
                        ("finetuned", "v051 微调策略")):
        item = summary[name]
        lines.append(f"| {label} | {item['weighted']:.9f} | "
                     f"{item['feasible']}/{results['cases']} |")
    parent = summary["parent"]["weighted"]
    finetuned = summary["finetuned"]["weighted"]
    lines += [
        "",
        f"v051 相对父策略的加权改善为 {100*(parent-finetuned)/parent:+.4f}%。",
        "这是内部验证报告，不是官方公开验证集成绩。",
        "",
        "[训练权重](checkpoints/v051/model.pt) · "
        "[内部验证](internal.json) · [运行日志](run.log)",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="一条命令训练并评测 PPO，结束后生成 summary.md。")
    parser.add_argument("mode", nargs="?", choices=("demo", "pretrain", "floorset", "operator-q"),
                        default="demo",
                        help="demo 用合成数据；pretrain 做参考布局预训练；floorset 是旧 ECBL PPO 的 v020 微调；"
                             "operator-q 从当前 v048 Q 微调到 v020 分布。")
    args = parser.parse_args()
    data = INITIAL / "data/transformer"
    if args.mode != "demo":
        missing = [str((data / name).relative_to(ROOT)) for name in ("manifest.json", "split_audit.json")
                   if not (data / name).is_file()]
        if missing:
            parser.error("本机缺少 FloorSet-Lite 训练数据文件\n  " + "\n  ".join(missing))
    v020_weights = INITIAL / "experiments/versions/v020_refined_reference/checkpoints/model.pt"
    if args.mode in ("floorset", "operator-q") and not v020_weights.is_file():
        parser.error(f"微调需要本机的 {v020_weights.relative_to(ROOT)}。可先用 pretrain 模式训练 PPO。")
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
        if args.mode == "demo":
            summary = run_demo(folder, log, env)
        elif args.mode == "pretrain":
            summary = run_pretrain(folder, log, env, data)
        elif args.mode == "floorset":
            summary = run_floorset(folder, log, env, data)
        else:
            summary = run_operator_q(folder, log, env, data)
    except subprocess.CalledProcessError as exc:
        print(f"运行在当前步骤退出。错误详情见 {log}", file=sys.stderr)
        return exc.returncode
    destination = folder / "summary.md"
    destination.write_text(summary + "\n", encoding="utf-8")
    print(f"\n{summary}\n\n结果摘要 {destination}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

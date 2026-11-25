"""Collect raw topology observations and real full-sizing outcomes on audited splits."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput, check_layout
from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.validate import selected_cases
from project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import Policy
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import SearchConfig
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import AnnealingConfig
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.environment import CalibratedEnvironment
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.features import POST_FEATURES
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.models import Regressor
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.features import REFERENCE_FEATURES
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.sizing import evaluate_sizes
from project.scripts.experiment_store import sha256

ROOT = Path(__file__).resolve().parents[2]
VERSIONS = ROOT / "project/ml/layout_refinement/experiments/versions"
VERSION = VERSIONS / "v013_calibrated_quality"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "project/ml/initial_placement/data/transformer")
    parser.add_argument("--actor", type=Path, default=VERSIONS / "v010_soft_observation/checkpoints/soft_observation_smoke_20261123.npz")
    parser.add_argument("--references", type=Path, default=VERSION / "checkpoints/references_20261123.npz")
    parser.add_argument("--split", required=True, choices=("training", "validation"))
    parser.add_argument("--per-scale", type=int, default=6)
    parser.add_argument("--sample-seed", type=int, default=20261211)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--pool", type=int, default=512)
    parser.add_argument("--sizing-seconds", type=float, default=20.)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if (args.output_dir.exists() or not args.output_dir.resolve().is_relative_to(ROOT / "project")
            or min(args.per_scale, args.candidates, args.pool, args.sizing_seconds) <= 0):
        parser.error("choose a new project output and positive budgets")
    policy = Policy.load(args.actor)
    reference = Regressor.load(args.references, REFERENCE_FEATURES, "reference")
    config = SearchConfig(**policy.metadata["search_config"])
    annealing = AnnealingConfig(**policy.metadata["annealing_config"])
    cases = LazyGroupFlowCases(args.data, args.split)
    from iccad2026_evaluate import compute_cost
    args.output_dir.mkdir(parents=True)
    provenance = dict(split=args.split, source=cases.source, per_scale=args.per_scale, sample_seed=args.sample_seed,
                      candidates=args.candidates, pool=args.pool, sizing_seconds=args.sizing_seconds,
                      search_config=asdict(config), annealing=asdict(annealing),
                      actor_sha256=sha256(args.actor), reference_sha256=sha256(args.references),
                      feature_names=POST_FEATURES,
                      source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in [Path(__file__).resolve(), *sorted(VERSION.glob("*.py"))]})
    (args.output_dir / "config.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    count = feasible = 0
    started = time.perf_counter()
    for case, (shard, index) in enumerate(selected_cases(cases.data, args.per_scale, args.sample_seed), 1):
        inputs, _ = cases.solve_inputs(shard, index)
        problem = ProblemInput.from_solve(*inputs)
        initial = cases.initial(inputs)
        initial_layout = np.asarray(initial.layout, dtype=float)
        if not check_layout(problem, initial_layout).is_feasible:
            raise ValueError("illegal GroupFlow initial placement")
        env = CalibratedEnvironment(problem, initial_layout, config.extend_factor, reference)
        root = evaluate_sizes(env, env.legacy.initial, config, annealing, 400,
                              time.perf_counter() + args.sizing_seconds, 1., 0)
        baseline = initial_layout
        if root.layout is not None and root.cost < env.objective.measure(baseline)[0]:
            baseline = root.layout
        env.set_baseline(baseline)
        rng, expanded = np.random.default_rng(args.sample_seed + case), set()
        for expansion in range(32):
            parents = [node for node in env.cache.values() if node.topology not in expanded]
            if not parents or env.counts["fast_scores"] >= args.pool:
                break
            parent = min(parents, key=lambda node: (-node.prior, node.snapshot.cost) if expansion % 4 == 3
                         else (node.snapshot.cost, node.depth))
            expanded.add(parent.topology)
            nodes, actions = env.candidates(parent, 64, 32, 16384, args.pool, rng, lambda: False)
            if nodes:
                _, scores, _ = policy.distribution(env.move_features(parent, nodes, actions, config.steps_per_episode))
                for rank, position in enumerate(np.argsort(-scores, kind="stable")):
                    nodes[position].prior = 1 - rank / max(1, len(nodes) - 1)
        ordered, signatures = [], set()
        for node in sorted(env.cache.values(), key=lambda n: n.snapshot.cost):
            signature = np.round(node.raw, 8).tobytes()
            if node is not env.root and signature not in signatures:
                ordered.append(node)
                signatures.add(signature)
        chosen = ordered[:min(2, args.candidates)]
        for node in sorted(ordered[:32], key=lambda n: (-n.prior, n.snapshot.cost)):
            if len(chosen) >= min(4, args.candidates):
                break
            if node not in chosen:
                chosen.append(node)
        if len(chosen) < args.candidates:
            remaining = [node for node in ordered if node not in chosen]
            for offset in np.linspace(0, len(remaining) - 1, min(args.candidates - len(chosen), len(remaining))).astype(int):
                chosen.append(remaining[offset])
        metrics = cases.data.shards[shard][6][index].reshape(-1)
        true_wire, true_area = max(float(metrics[-2] + metrics[-1]), 1e-6), max(float(metrics[0]), 1e-6)
        group = cases.data.records[shard]["sha256"] + ":" + str(index)
        for rank, node in enumerate(chosen):
            features = env.observations([node])[0]
            began = time.perf_counter()
            outcome = evaluate_sizes(env, env.state(node), config, annealing, 400,
                                     began + args.sizing_seconds, 1., (rank + 1) * config.steps_per_episode)
            valid = outcome.layout is not None and check_layout(problem, outcome.layout).is_feasible
            target, optimized = None, None
            if valid:
                _, soft, measured = env.objective.measure(outcome.layout)
                optimized = (measured["wire"], measured["bbox_area"], soft.violations_relative)
                target = [float(np.log((optimized[k] + 1e-9) / (node.raw_metrics[k] + 1e-9))) for k in (0, 1)]
                target.append(optimized[2] - node.raw_metrics[2])
            truth = lambda v: compute_cost(v[0] / true_wire - 1, v[1] / true_area - 1, v[2], 1., True)
            record = dict(group=group, case=case, blocks=problem.block_count, layout_index=index, rank=rank,
                          features=features.tolist(), target=target, feasible=bool(valid),
                          raw_metrics=node.raw_metrics, optimized_metrics=optimized,
                          old_raw_cost=float(env.screen.objective.measure(node.raw)[0]),
                          calibrated_raw_cost=node.raw_cost, actual_cost=truth(optimized) if valid else 10.,
                          raw_official_cost=truth(node.raw_metrics), initial_official_cost=truth(env.initial_metrics),
                          predicted_references=(env.objective.wire_reference, env.objective.area_reference),
                          seconds=time.perf_counter() - began, size_trials=outcome.trials, lp_calls=outcome.lp_calls,
                          failure_reasons=outcome.failure_reasons, depth=node.depth)
            with (args.output_dir / "records.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")
            with (args.output_dir / "layouts.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(group=group, rank=rank, raw=node.raw.tolist(),
                                       optimized=outcome.layout.tolist() if valid else None), allow_nan=False) + "\n")
            count += 1
            feasible += int(valid)
            if (rank + 1) % 2 == 0:
                print(json.dumps(dict(split=args.split, case=case, blocks=problem.block_count,
                                      candidates_done=rank + 1, total=count, feasible=feasible)), flush=True)
    result = dict(**provenance, rows=count, feasible=feasible, seconds=time.perf_counter() - started,
                  records_sha256=sha256(args.output_dir / "records.jsonl"))
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({k: result[k] for k in ("split", "rows", "feasible", "seconds", "records_sha256")}))


if __name__ == "__main__":
    main()

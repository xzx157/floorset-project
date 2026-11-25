"""Paired validation of raw-frontier search with deferred quality forecasts."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput, check_layout
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import SearchBudget
from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.validate import selected_cases
from project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.inference import SoftObservationRefiner
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import Policy
from project.ml.layout_refinement.experiments.versions.v012_budgeted_guided.search import (
    GuidedSearchBudget, GuidedSearchConfig, GuidedTopologyRefiner,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search import (
    GuidedSearchConfig as CalibratedConfig, GuidedTopologyRefiner as CalibratedRefiner,
)
from project.ml.layout_refinement.experiments.versions.v014_bounded_quality.search import GuidedTopologyRefiner as BoundedRefiner
from project.ml.layout_refinement.experiments.versions.v015_deferred_quality.search import GuidedTopologyRefiner as DeferredRefiner
from project.scripts.experiment_store import sha256


ROOT = Path(__file__).resolve().parents[2]
VERSIONS = ROOT / "project/ml/layout_refinement/experiments/versions"


class CountedPolicy:
    def __init__(self, policy):
        self.base = policy
        self.reset()

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "base"), name)

    def reset(self):
        self.menus = self.candidates = 0

    def choose(self, state, moves, rng):
        self.menus += 1
        self.candidates += len(moves)
        return self.base.choose(state, moves, rng)

    def distribution(self, moves):
        self.menus += 1
        self.candidates += len(moves)
        return self.base.distribution(moves)


def summarize(records, methods, score):
    result = {}
    for method in methods:
        rows = [r["results"][method] for r in records]
        result[method] = dict(
            cost=score([r["cost"] for r in rows], [r["blocks"] for r in records]),
            feasible=sum(r["feasible"] for r in rows), runs=len(rows),
            **{key: sum(r[key] for r in rows) for key in
               ("solve_seconds", "phase_seconds", "lp_calls", "size_trials", "sizing_evaluations", "actor_candidates", "actor_menus")},
            unique_fast_scores=sum(r.get("fast_scores", 0) for r in rows),
            **{key: sum(r["metrics"][key] for r in rows) for key in
               ("boundary_violations", "grouping_violations", "mib_violations")},
        )
    baseline = "periodic8" if "periodic8" in methods else methods[0]
    for method in methods:
        deltas = [r["results"][method]["cost"] - r["results"][baseline]["cost"] for r in records]
        result[method]["vs_" + baseline] = dict(better=sum(d < -1e-7 for d in deltas),
                                               equal=sum(abs(d) <= 1e-7 for d in deltas),
                                               worse=sum(d > 1e-7 for d in deltas))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-data", type=Path, default=ROOT / "project/ml/initial_placement/data/transformer")
    parser.add_argument("--checkpoint", type=Path, default=VERSIONS / "v010_soft_observation/checkpoints/soft_observation_smoke_20261123.npz")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--references", type=Path, default=VERSIONS / "v013_calibrated_quality/checkpoints/references_20261123.npz")
    parser.add_argument("--post-model", type=Path, default=VERSIONS / "v013_calibrated_quality/checkpoints/post_sizing_20261123.npz")
    parser.add_argument("--bounded-model", type=Path, default=VERSIONS / "v014_bounded_quality/checkpoints/post_sizing_forest_20261123.npz")
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--scales", nargs="+", type=int, default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--sample-seed", type=int, default=20261125)
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--modes", nargs="+", choices=("periodic8", "guided64", "calibrated", "predicted", "bounded", "deferred"),
                        default=["calibrated", "deferred"])
    parser.add_argument("--search-fraction", type=float, default=.45)
    parser.add_argument("--finalists", type=int, default=6)
    args = parser.parse_args()
    if (args.output_dir.exists() or not args.output_dir.resolve().is_relative_to(ROOT / "project")
            or args.per_scale < 1 or min(args.seeds) < 0 or args.sample_seed < 0
            or len(set(args.seeds)) != len(args.seeds) or len(set(args.modes)) != len(args.modes)):
        parser.error("choose a new project directory, positive counts and unique nonnegative seeds/modes")
    load_started = time.perf_counter()
    ordinary = SoftObservationRefiner.from_checkpoint(args.checkpoint)
    config = GuidedSearchConfig(search_fraction=args.search_fraction, finalists=args.finalists)
    guided = GuidedTopologyRefiner.from_checkpoint(args.checkpoint, config)
    calibrated = CalibratedRefiner.from_checkpoints(args.checkpoint, args.references, config=CalibratedConfig(
        search_fraction=args.search_fraction, finalists=args.finalists, use_prediction=False))
    predicted = CalibratedRefiner.from_checkpoints(args.checkpoint, args.references, args.post_model,
        config=CalibratedConfig(search_fraction=args.search_fraction, finalists=args.finalists))
    bounded = BoundedRefiner.from_checkpoints(args.checkpoint, args.references, args.bounded_model)
    deferred = DeferredRefiner.from_checkpoints(args.checkpoint, args.references, args.bounded_model)
    all_models = dict(periodic8=ordinary, guided64=guided, calibrated=calibrated, predicted=predicted, bounded=bounded, deferred=deferred)
    model_loading_seconds = time.perf_counter() - load_started
    models = {name: all_models[name] for name in args.modes}
    for model in models.values():
        model.policy = CountedPolicy(model.policy)
    budget = SearchBudget(max_seconds=args.seconds)
    guided_budget = GuidedSearchBudget(max_seconds=args.seconds)
    digest = sha256(args.checkpoint)
    reference_digest, post_digest = sha256(args.references), sha256(args.post_model)
    bounded_digest = sha256(args.bounded_model)
    cases = LazyGroupFlowCases(args.internal_data, args.split)
    from iccad2026_evaluate import compute_total_score, evaluate_solution

    args.output_dir.mkdir(parents=True, exist_ok=False)
    config_record = dict(split=args.split, source=cases.source, checkpoint_sha256=digest, reference_sha256=reference_digest, post_model_sha256=post_digest, bounded_model_sha256=bounded_digest,
                         configuration=asdict(config), old_configuration=asdict(ordinary.config),
                         calibrated_configuration=asdict(calibrated.config), predicted_configuration=asdict(predicted.config), bounded_configuration=asdict(bounded.config), deferred_configuration=asdict(deferred.config),
                         model_loading_seconds=model_loading_seconds,
                         annealing=asdict(ordinary.annealing), budget=asdict(budget), guided_budget=asdict(guided_budget),
                         modes=args.modes, scales=args.scales, seeds=args.seeds, per_scale=args.per_scale,
                         sample_seed=args.sample_seed, runtime_factor=1.,
                         source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in
                                        [Path(__file__).resolve(), *sorted((VERSIONS / "v011_guided_topology").glob("*.py")),
                                         *sorted((VERSIONS / "v012_budgeted_guided").glob("*.py")),
                                         *sorted((VERSIONS / "v013_calibrated_quality").glob("*.py")),
                                         *sorted((VERSIONS / "v014_bounded_quality").glob("*.py")),
                                         *sorted((VERSIONS / "v015_deferred_quality").glob("*.py"))]})
    (args.output_dir / "config.json").write_text(json.dumps(config_record, indent=2), encoding="utf-8")
    records = []
    for case, (shard_id, index) in enumerate(selected_cases(cases.data, args.per_scale, args.sample_seed), 1):
        if cases.data.records[shard_id]["blocks"] not in args.scales:
            continue
        inputs, reference = cases.solve_inputs(shard_id, index)
        n, areas, b2b, p2b, pins, flags, _ = inputs
        began = time.perf_counter()
        initial = cases.initial(inputs)
        problem = ProblemInput.from_solve(*inputs)
        stage_one = time.perf_counter() - began
        if not check_layout(problem, initial.layout).is_feasible:
            raise ValueError("illegal initial placement")
        metrics = cases.data.shards[shard_id][6][index].reshape(-1)
        baseline = dict(area_baseline=float(metrics[0]), hpwl_baseline=float(metrics[-2] + metrics[-1]))
        for seed in args.seeds:
            order = list(models)
            offset = len(records) % len(order)
            order = order[offset:] + order[:offset]
            outputs = {}
            for label in order:
                model = models[label]
                model.policy.reset()
                cap = replace(budget if label == "periodic8" else guided_budget, seed=seed)
                began = time.perf_counter()
                result = model.refine(problem, initial, cap)
                positions = result.layout.tolist()
                elapsed = time.perf_counter() - began
                outputs[label] = (result, positions, elapsed, model.policy.menus, model.policy.candidates)
            results, layouts = {}, {}
            for label, (result, positions, elapsed, menus, candidate_count) in outputs.items():
                scored = evaluate_solution(dict(positions=positions, runtime=1.), baseline, flags,
                                           b2b, p2b, pins, areas, reference, median_runtime=1.)
                feasible = scored.is_feasible and check_layout(problem, result.layout).is_feasible
                counts = (dict(fast_scores=result.fast_scores, topology_trials=result.topology_trials,
                               expansions=result.expansions, sizing_evaluations=result.sizing_evaluations)
                          if result.schema_version == 4 else
                          dict(sizing_evaluations=result.evaluations, trajectory_steps=result.steps))
                results[label] = dict(cost=scored.cost if feasible else 10., feasible=bool(feasible),
                                      solve_seconds=stage_one + elapsed, phase_seconds=elapsed,
                                      lp_calls=result.lp_calls, size_trials=result.size_trials,
                                      actor_menus=menus, actor_candidates=candidate_count,
                                      proxy=result.best_cost, metrics=asdict(scored), **counts,
                                      stop_reason=result.stop_reason, diagnostics=result.diagnostics)
                layouts[label] = positions
            record = dict(case=case, blocks=n, layout_index=index, seed=seed,
                          shard_sha256=cases.data.records[shard_id]["sha256"], results=results)
            records.append(record)
            with (args.output_dir / "records.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            with (args.output_dir / "layouts.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(case=case, seed=seed, layouts=layouts), allow_nan=False) + "\n")
            print(json.dumps(dict(case=case, blocks=n, index=index, seed=seed,
                                  methods={name: dict(cost=r["cost"], actor_candidates=r["actor_candidates"],
                                                      fast_unique=r.get("fast_scores"), sizing=r["sizing_evaluations"],
                                                      lp=r["lp_calls"]) for name, r in results.items()})), flush=True)
    if (not records or sha256(args.checkpoint) != digest or sha256(args.references) != reference_digest
            or sha256(args.post_model) != post_digest or sha256(args.bounded_model) != bounded_digest):
        raise RuntimeError("empty selection or checkpoint changed during evaluation")
    for path, expected in config_record["source_sha256"].items():
        if sha256(ROOT / path) != expected:
            raise RuntimeError("source changed during benchmark: " + path)
    summary = dict(**config_record, aggregate=summarize(records, args.modes, compute_total_score),
                   by_scale={str(n): summarize([r for r in records if r["blocks"] == n], args.modes, compute_total_score)
                             for n in sorted({r["blocks"] for r in records})}, records=records)
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print(json.dumps(summary["aggregate"], allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

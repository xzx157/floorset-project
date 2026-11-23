"""Isolate shortlist prediction using identical graph caches and full sizing counts."""

from dataclasses import asdict
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput, check_layout
from project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search import (
    GuidedTopologyRefiner as RawRefiner, GuidedSearchConfig as RawConfig, GuidedSearchBudget,
)
from project.ml.layout_refinement.experiments.versions.v015_deferred_quality.search import GuidedTopologyRefiner as DeferredRefiner
from project.scripts.experiment_store import sha256

ROOT = Path(__file__).resolve().parents[2]
VERSIONS = ROOT / "project/ml/layout_refinement/experiments/versions"


class TraceGraph:
    def _shortlist(self, env, limit):
        items = sorted((repr(node.topology), hashlib.sha256(node.raw.tobytes()).hexdigest()) for node in env.cache.values())
        self.graph_trace = dict(sha256=hashlib.sha256(json.dumps(items).encode()).hexdigest(),
                                fast_scores=env.counts["fast_scores"], unique_topologies=len(env.cache))
        return super()._shortlist(env, limit)


class Raw(TraceGraph, RawRefiner):
    pass


class Deferred(TraceGraph, DeferredRefiner):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() or not args.output_dir.resolve().is_relative_to(ROOT / "project"):
        parser.error("use a new project output directory")
    cases = LazyGroupFlowCases(ROOT / "project/ml/initial_placement/data/transformer", "validation")
    from iccad2026_evaluate import evaluate_solution, compute_total_score
    actor = VERSIONS / "v010_soft_observation/checkpoints/soft_observation_smoke_20261123.npz"
    reference = VERSIONS / "v013_calibrated_quality/checkpoints/references_20261123.npz"
    forest = VERSIONS / "v014_bounded_quality/checkpoints/post_sizing_forest_20261123.npz"
    models = dict(calibrated=Raw.from_checkpoints(actor, reference, config=RawConfig(use_prediction=False)),
                  deferred=Deferred.from_checkpoints(actor, reference, forest))
    selected = [(21, 39), (101, 42), (120, 87), (120, 42)]
    budget = GuidedSearchBudget(max_seconds=180., max_fast_scores=512, max_expansions=256,
                               max_sizing_evaluations=7, max_geometry_calls=112, geometry_max_seconds=2., seed=0)
    config = dict(split="validation", selected=selected, budget=asdict(budget), seed=0, source=cases.source,
                  purpose="same canonical raw topology cache; 7 complete sizing passes, up to 112 LP; no short wall-clock censoring",
                  checkpoints_sha256=dict(actor=sha256(actor), reference=sha256(reference), forest=sha256(forest)),
                  source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in [Path(__file__),
                      *sorted((VERSIONS / "v013_calibrated_quality").glob("*.py")),
                      *sorted((VERSIONS / "v014_bounded_quality").glob("*.py")),
                      *sorted((VERSIONS / "v015_deferred_quality").glob("*.py"))]})
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    rows = []
    for case, (n, index) in enumerate(selected):
        shard = next(i for i, record in enumerate(cases.data.records) if record["blocks"] == n)
        if (shard, index) not in cases.data.indices:
            raise ValueError("selected example is not in clean internal validation")
        inputs, labels = cases.solve_inputs(shard, index)
        problem, initial = ProblemInput.from_solve(*inputs), cases.initial(inputs)
        outputs = {}
        order = list(models) if case % 2 == 0 else list(reversed(models))
        for name in order:
            began = time.perf_counter()
            result = models[name].refine(problem, initial, budget)
            if result.fast_scores != budget.max_fast_scores or result.sizing_evaluations != 7:
                raise RuntimeError("ablation did not complete its fixed graph/evaluation budget")
            outputs[name] = (result, time.perf_counter() - began, dict(models[name].graph_trace))
        if outputs["calibrated"][2] != outputs["deferred"][2]:
            raise RuntimeError("graph caches differ; shortlist comparison is not isolated")
        metrics = cases.data.shards[shard][6][index].reshape(-1)
        baseline = dict(area_baseline=float(metrics[0]), hpwl_baseline=float(metrics[-2] + metrics[-1]))
        results = {}
        for name, (result, elapsed, graph) in outputs.items():
            score = evaluate_solution(dict(positions=result.layout.tolist(), runtime=1.), baseline,
                                      inputs[5], inputs[2], inputs[3], inputs[4], inputs[1], labels, median_runtime=1.)
            valid = score.is_feasible and check_layout(problem, result.layout).is_feasible
            results[name] = dict(cost=score.cost if valid else 10., feasible=bool(valid),
                                 seconds=elapsed, lp_calls=result.lp_calls, size_trials=result.size_trials,
                                 sizing_evaluations=result.sizing_evaluations, graph=graph,
                                 diagnostics=result.diagnostics, metrics=asdict(score))
            with (args.output_dir / "layouts.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(blocks=n, index=index, method=name, layout=result.layout.tolist())) + "\n")
        row = dict(blocks=n, index=index, seed=0, results=results)
        rows.append(row)
        with (args.output_dir / "records.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(dict(blocks=n, index=index, costs={k: v["cost"] for k, v in results.items()},
                              lp={k: v["lp_calls"] for k, v in results.items()}, graph_equal=True)), flush=True)
    aggregate = {name: dict(cost=compute_total_score([r["results"][name]["cost"] for r in rows], [r["blocks"] for r in rows]),
                            feasible=sum(r["results"][name]["feasible"] for r in rows),
                            lp_calls=sum(r["results"][name]["lp_calls"] for r in rows),
                            size_trials=sum(r["results"][name]["size_trials"] for r in rows)) for name in models}
    for path, expected in config["source_sha256"].items():
        if sha256(ROOT / path) != expected:
            raise RuntimeError("ablation source changed")
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(dict(**config, aggregate=aggregate, rows=rows), f, indent=2, allow_nan=False)
    print(json.dumps(aggregate), flush=True)


if __name__ == "__main__":
    main()

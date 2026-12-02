"""P0S: compare fast-score caps under the public ten-second search budget."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
)
from project.ml.layout_refinement.experiments.versions.v015_deferred_quality.search import (
    GuidedSearchBudget,
)
from project.ml.layout_refinement.experiments.versions.v018_graph_ppo.inference import (
    load_refiner,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    DATA_ROOT,
    DEFAULT_PERTURB_STEPS,
    PROJECT,
    REFERENCE_MODEL,
    ReferenceGraphCases,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    official_metrics,
    score_total,
)
from project.scripts.experiment_store import sha256


ACTOR = (
    PROJECT
    / "ml/layout_refinement/experiments/versions/v019_graph_advantage/"
    "checkpoints/retrain_20261124/final.npz"
)
POST_MODEL = (
    PROJECT
    / "ml/layout_refinement/experiments/versions/v014_bounded_quality/"
    "checkpoints/post_sizing_forest_20261123.npz"
)


def _method(cap):
    return f"timed_{int(cap)}"


def aggregate(rows, caps):
    caps = tuple(sorted({int(value) for value in caps}))
    baseline = _method(caps[0])
    result = {}
    for cap in caps:
        key = _method(cap)
        finite = [
            row
            for row in rows
            if row[key]["official_cost"] is not None
            and np.isfinite(row[key]["official_cost"])
        ]
        baseline_rows = [
            row
            for row in finite
            if row[baseline]["official_cost"] is not None
            and np.isfinite(row[baseline]["official_cost"])
        ]
        result[key] = dict(
            cap=cap,
            cases=len(finite),
            feasible=int(sum(row[key]["feasible"] for row in finite)),
            weighted_official=(
                score_total(
                    [
                        dict(blocks=row["blocks"], value=row[key]["official_cost"])
                        for row in finite
                    ],
                    "value",
                )
                if finite
                else None
            ),
            mean_official=(
                float(np.mean([row[key]["official_cost"] for row in finite]))
                if finite
                else None
            ),
            wins_vs_baseline=int(sum(
                row[key]["official_cost"] < row[baseline]["official_cost"] - 1e-9
                for row in baseline_rows
            )),
            ties_vs_baseline=int(sum(
                abs(row[key]["official_cost"] - row[baseline]["official_cost"]) <= 1e-9
                for row in baseline_rows
            )),
            losses_vs_baseline=int(sum(
                row[key]["official_cost"] > row[baseline]["official_cost"] + 1e-9
                for row in baseline_rows
            )),
            improved_vs_initial=int(sum(
                row[key]["official_cost"] < row["initial"] - 1e-9 for row in finite
            )),
            completed_full_sizing=int(sum(
                row[key]["sizing_evaluations"] == 7 for row in finite
            )),
            mean_fast_scores=(
                float(np.mean([row[key]["fast_scores"] for row in finite]))
                if finite
                else None
            ),
            mean_lp=(
                float(np.mean([row[key]["lp_calls"] for row in finite]))
                if finite
                else None
            ),
            median_wall_seconds=float(
                statistics.median([row[key]["wall_seconds"] for row in finite])
            )
            if finite
            else None,
            p95_wall_seconds=float(
                np.quantile([row[key]["wall_seconds"] for row in finite], .95)
                if finite
                else None
            ),
            stop_reasons={
                reason: int(sum(row[key]["stop_reason"] == reason for row in finite))
                for reason in sorted({row[key]["stop_reason"] for row in finite})
            },
        )
    result["baseline"] = baseline
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--actor", type=Path, default=ACTOR)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--post-model", type=Path, default=POST_MODEL)
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--perturb-steps", type=int, nargs="+", default=DEFAULT_PERTURB_STEPS)
    parser.add_argument("--fast-caps", type=int, nargs="+", default=[512, 1024, 4096])
    parser.add_argument("--max-seconds", type=float, default=10.)
    parser.add_argument("--seed", type=int, default=20261261)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    caps = tuple(sorted({int(value) for value in args.fast_caps}))
    if not caps or caps[0] < 1:
        parser.error("fast caps must be positive")
    if args.per_scale < 1 or not np.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("per-scale must be positive and max-seconds must be finite and positive")
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    output.mkdir(parents=True)

    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=args.perturb_steps,
        sample_seed=args.seed,
    )
    refiner = load_refiner(args.actor, args.reference_model, args.post_model)
    config = dict(
        phase="P0S",
        groupflow_used=False,
        source=cases.source,
        actor_sha256=sha256(args.actor),
        reference_model_sha256=sha256(args.reference_model),
        post_model_sha256=sha256(args.post_model),
        fast_caps=list(caps),
        max_seconds=args.max_seconds,
        arguments={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    )
    (output / "config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    rows, skipped = [], {}
    started = time.perf_counter()
    for position in range(len(cases)):
        try:
            case = cases.case_at(position, np.random.default_rng(args.seed + position))
        except RejectedCase as exc:
            skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
            continue
        initial = official_metrics(case, np.asarray(case.initial.layout, dtype=float))
        row = dict(
            group=case.group,
            blocks=int(case.blocks),
            perturb_steps=int(case.perturb_steps),
            initial=float(initial.cost),
            initial_feasible=bool(initial.is_feasible),
        )
        for cap in caps:
            budget = GuidedSearchBudget(
                max_fast_scores=cap,
                max_seconds=args.max_seconds,
                seed=args.seed,
            )
            wall_started = time.perf_counter()
            result = refiner.refine(
                case.problem,
                replace(case.initial),
                budget,
            )
            wall_seconds = time.perf_counter() - wall_started
            scored = official_metrics(case, result.layout)
            row[_method(cap)] = dict(
                official_cost=float(scored.cost) if np.isfinite(scored.cost) else None,
                feasible=bool(scored.is_feasible),
                solver_best_cost=float(result.best_cost),
                wall_seconds=float(wall_seconds),
                fast_scores=int(result.fast_scores),
                lp_calls=int(result.lp_calls),
                sizing_evaluations=int(result.sizing_evaluations),
                topology_trials=int(result.topology_trials),
                unique_topologies=int(result.unique_topologies),
                expansions=int(result.expansions),
                stop_reason=result.stop_reason,
                screening_stop_reason=result.diagnostics.get("screening_stop_reason"),
                screening_seconds=float(result.diagnostics.get("screening_seconds", 0.)),
                shortlist_size=int(result.diagnostics.get("shortlist_size", 0)),
            )
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    if not rows:
        raise RuntimeError("no P0S rows completed")
    summary = dict(
        cases=len(rows),
        per_scale=args.per_scale,
        sample_seed=args.seed,
        max_seconds=args.max_seconds,
        fast_caps=list(caps),
        skip_count=sum(skipped.values()),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate(rows, caps),
        rows=rows,
    )
    (output / "p0s.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "aggregate": summary["aggregate"],
                "skip_count": summary["skip_count"],
                "elapsed_seconds": summary["elapsed_seconds"],
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

"""P0Z: real sizing probes inside diverse action-RL archive generation."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import (
    SearchConfig,
)
from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
)
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import (
    AnnealingConfig,
)
from project.ml.layout_refinement.experiments.versions.v012_budgeted_guided.search import (
    GuidedSearchBudget,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search import (
    GuidedSearchConfig as StockConfig,
    GuidedTopologyRefiner as StockRefiner,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    DATA_ROOT,
    DEFAULT_PERTURB_STEPS,
    PROJECT,
    REFERENCE_ACTOR,
    REFERENCE_MODEL,
    ReferenceGraphCases,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    load_reference_model,
    load_reference_policy,
    official_metrics,
    score_total,
)
from project.ml.layout_refinement.experiments.versions.v043_action_attention_refinement.policy import (
    ActionAttentionPolicy,
)
from project.ml.layout_refinement.experiments.versions.v043_action_attention_refinement.search import (
    ActionAttentionGARefiner,
    GARLConfig,
)
from project.ml.layout_refinement.experiments.versions.v044_finalist_selector.selector import (
    FinalistSelector,
)
from project.ml.layout_refinement.experiments.versions.v045_diverse_archive.search import (
    DiverseArchiveGARefiner,
)
from project.scripts.experiment_store import sha256

from .search import SizingProbeArchiveGARefiner


def _budget(args):
    return GuidedSearchBudget(
        max_topology_trials=args.raw_evaluations,
        max_fast_scores=args.raw_evaluations,
        max_expansions=args.generations,
        max_sizing_evaluations=7,
        max_geometry_calls=28,
        max_seconds=args.search_seconds,
        geometry_max_seconds=args.per_lp_seconds,
        seed=args.seed,
    )


def _record(case, result, elapsed):
    scored = official_metrics(case, result.layout)
    return dict(
        official_cost=float(scored.cost),
        feasible=bool(scored.is_feasible),
        raw_cost=float(result.best_cost),
        raw_evaluations=int(result.fast_scores),
        lp_calls=int(result.lp_calls),
        sizing_evaluations=int(result.sizing_evaluations),
        generations=int(result.diagnostics.get("generations", 0)),
        archive_size=int(result.diagnostics.get("archive_size", 0)),
        finalist_selection=result.diagnostics.get("finalist_selection"),
        rl_archive_stats=result.diagnostics.get("rl_archive_stats"),
        sizing_probes=result.diagnostics.get("sizing_probes"),
        elapsed_seconds=float(elapsed),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--raw-evaluations", type=int, default=128)
    parser.add_argument("--seed-fast-scores", type=int, default=64)
    parser.add_argument("--stock-fast-scores", type=int, default=256)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--rl-steps", type=int, default=3)
    parser.add_argument("--trajectories", type=int, default=2)
    parser.add_argument("--allow-regression-steps", type=int, default=1)
    parser.add_argument("--probe-budget", type=int, default=1)
    parser.add_argument("--candidate-pool", type=int, default=12)
    parser.add_argument("--selector-pool", type=int, default=12)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--lp-trials", type=int, default=4)
    parser.add_argument("--search-seconds", type=float, default=90.)
    parser.add_argument("--per-lp-seconds", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=20261330)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(
        args.per_scale,
        args.raw_evaluations,
        args.seed_fast_scores,
        args.stock_fast_scores,
        args.generations,
        args.population,
        args.rl_steps,
        args.trajectories,
        args.candidate_pool,
        args.selector_pool,
        args.proposals,
        args.lp_trials,
    ) < 1:
        parser.error("sample and search counts must be positive")
    if args.allow_regression_steps < 0 or args.probe_budget < 0:
        parser.error("regression/probe counts must be nonnegative")
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    output.mkdir(parents=True)
    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.seed,
    )
    reference = load_reference_model(args.reference_model)
    policy = ActionAttentionPolicy.load(args.policy)
    selector = FinalistSelector.load(args.selector)
    stock_policy = load_reference_policy(REFERENCE_ACTOR)[0]
    geometry = SearchConfig()
    annealing = AnnealingConfig(
        proposals=args.proposals,
        lp_trials=args.lp_trials,
    )
    config = GARLConfig(
        population_size=args.population,
        elite_count=max(2, args.population // 4),
        generations=args.generations,
        max_raw_evaluations=args.raw_evaluations,
        seed_fast_scores=args.seed_fast_scores,
        candidate_pool=args.candidate_pool,
        rl_children=1,
        rl_steps=args.rl_steps,
        rl_population=False,
        finalists=6,
    )
    common = dict(
        geometry_config=geometry,
        annealing=annealing,
        rng_seed=args.seed,
    )
    refiners = {
        "ga_raw": ActionAttentionGARefiner(
            policy,
            reference,
            config,
            use_rl=False,
            **common,
        ),
        "action_rl": ActionAttentionGARefiner(
            policy,
            reference,
            config,
            use_rl=True,
            **common,
        ),
        "diverse_archive": DiverseArchiveGARefiner(
            policy,
            reference,
            config,
            selector=selector,
            trajectories=args.trajectories,
            allow_regression_steps=args.allow_regression_steps,
            selector_pool=args.selector_pool,
            use_rl=True,
            **common,
        ),
        "sizing_probe": SizingProbeArchiveGARefiner(
            policy,
            reference,
            config,
            selector=selector,
            trajectories=args.trajectories,
            allow_regression_steps=args.allow_regression_steps,
            selector_pool=args.selector_pool,
            probe_budget=args.probe_budget,
            use_rl=True,
            **common,
        ),
    }
    stock = StockRefiner(
        stock_policy,
        reference,
        None,
        StockConfig(
            use_policy=False,
            use_prediction=False,
            finalists=6,
            search_fraction=.90,
        ),
        geometry_config=geometry,
        annealing=annealing,
    )
    (output / "config.json").write_text(
        json.dumps(
            dict(
                phase="P0Z",
                groupflow_used=False,
                source=cases.source,
                policy_sha256=sha256(args.policy),
                selector_sha256=sha256(args.selector),
                reference_model_sha256=sha256(args.reference_model),
                arguments={
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                },
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n",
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
        row = dict(group=case.group, blocks=int(case.blocks))
        stock_started = time.perf_counter()
        stock_result = stock.refine(
            case.problem,
            case.initial,
            replace(
                _budget(args),
                max_fast_scores=args.stock_fast_scores,
                max_topology_trials=16384,
                seed=args.seed + case.blocks * 1009,
            ),
        )
        row["stock"] = _record(case, stock_result, time.perf_counter() - stock_started)
        print(json.dumps({"group": case.group, "method": "stock", **row["stock"]}), flush=True)
        for name in ("ga_raw", "action_rl", "diverse_archive", "sizing_probe"):
            method_started = time.perf_counter()
            result = refiners[name].refine(
                case.problem,
                case.initial,
                replace(_budget(args), seed=args.seed + case.blocks * 1009),
            )
            row[name] = _record(
                case,
                result,
                time.perf_counter() - method_started,
            )
            print(json.dumps({"group": case.group, "method": name, **row[name]}), flush=True)
        matched = replace(
            config,
            max_raw_evaluations=max(
                config.max_raw_evaluations,
                int(row["sizing_probe"]["raw_evaluations"]),
            ),
            generations=max(config.generations, 64),
        )
        matched_refiner = ActionAttentionGARefiner(
            policy,
            reference,
            matched,
            use_rl=False,
            **common,
        )
        matched_started = time.perf_counter()
        matched_result = matched_refiner.refine(
            case.problem,
            case.initial,
            replace(_budget(args), seed=args.seed + case.blocks * 1009),
        )
        row["matched_ga"] = _record(
            case,
            matched_result,
            time.perf_counter() - matched_started,
        )
        print(json.dumps({"group": case.group, "method": "matched_ga", **row["matched_ga"]}), flush=True)
        rows.append(row)
    if not rows:
        raise RuntimeError("no P0Z rows completed")
    methods = ("stock", "ga_raw", "action_rl", "diverse_archive", "sizing_probe", "matched_ga")
    aggregate = {
        name: dict(
            weighted_official=score_total(
                [dict(blocks=row["blocks"], value=row[name]["official_cost"]) for row in rows],
                "value",
            ),
            mean_official=float(np.mean([row[name]["official_cost"] for row in rows])),
            wins_vs_diverse=int(
                sum(row[name]["official_cost"] < row["diverse_archive"]["official_cost"] - 1e-9 for row in rows)
            ),
            ties_vs_diverse=int(
                sum(abs(row[name]["official_cost"] - row["diverse_archive"]["official_cost"]) <= 1e-9 for row in rows)
            ),
            losses_vs_diverse=int(
                sum(row[name]["official_cost"] > row["diverse_archive"]["official_cost"] + 1e-9 for row in rows)
            ),
            feasible=int(sum(row[name]["feasible"] for row in rows)),
            min_lp=int(min(row[name]["lp_calls"] for row in rows)),
            max_lp=int(max(row[name]["lp_calls"] for row in rows)),
            mean_raw_evaluations=float(np.mean([row[name]["raw_evaluations"] for row in rows])),
            mean_seconds=float(np.mean([row[name]["elapsed_seconds"] for row in rows])),
        )
        for name in methods
    }
    summary = dict(
        cases=len(rows),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate,
        rows=rows,
    )
    (output / "p0z.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "aggregate": aggregate,
                "skip_count": sum(skipped.values()),
                "elapsed_seconds": summary["elapsed_seconds"],
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

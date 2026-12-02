"""P0U: equal-raw-evaluation and equal-LP GA versus GA+RL comparison."""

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
    REFERENCE_MODEL,
    REFERENCE_ACTOR,
    ReferenceGraphCases,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    load_reference_model,
    load_reference_policy,
    official_metrics,
    score_total,
)
from project.scripts.experiment_store import sha256

from .policy import AcceptRejectPolicy
from .search import GARLConfig, HypergraphGARefiner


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
        elapsed_seconds=float(elapsed),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--raw-evaluations", type=int, default=256)
    parser.add_argument("--seed-fast-scores", type=int, default=128)
    parser.add_argument("--stock-fast-scores", type=int, default=512)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--rl-children", type=int, default=1)
    parser.add_argument("--rl-steps", type=int, default=3)
    parser.add_argument("--accept-steps", type=int, default=3)
    parser.add_argument("--proposal-pool", type=int, default=8)
    parser.add_argument("--accept-threshold", type=float, default=.5)
    parser.add_argument("--rl-population-archive", action="store_true")
    parser.add_argument("--rl-raw-window", type=int, default=5)
    parser.add_argument("--rl-every", type=int, default=1)
    parser.add_argument("--candidate-pool", type=int, default=12)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--lp-trials", type=int, default=4)
    parser.add_argument("--search-seconds", type=float, default=120.)
    parser.add_argument("--per-lp-seconds", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=20261272)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(
        args.per_scale,
        args.raw_evaluations,
        args.seed_fast_scores,
        args.stock_fast_scores,
        args.generations,
        args.population,
        args.candidate_pool,
        args.rl_raw_window,
        args.rl_every,
        args.accept_steps,
        args.proposal_pool,
        args.proposals,
        args.lp_trials,
    ) < 1:
        parser.error("sample and search counts must be positive")
    if args.rl_children < 0 or args.rl_steps < 0:
        parser.error("RL counts must be nonnegative")
    if args.rl_raw_window < 1:
        parser.error("RL raw window must be positive")
    if args.rl_every < 1:
        parser.error("RL period must be positive")
    if args.accept_steps < 1 or args.proposal_pool < 1:
        parser.error("accept steps/proposal pool must be positive")
    if not 0 <= args.accept_threshold <= 1:
        parser.error("accept threshold must be in [0, 1]")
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
    policy = AcceptRejectPolicy.load(args.policy)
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
        rl_children=args.rl_children,
        rl_steps=args.rl_steps,
        accept_steps=args.accept_steps,
        proposal_pool=args.proposal_pool,
        accept_threshold=args.accept_threshold,
        rl_population=not args.rl_population_archive,
        rl_raw_window=args.rl_raw_window,
        rl_every=args.rl_every,
        finalists=6,
    )
    refiners = {
        "ga_raw": HypergraphGARefiner(
            policy,
            reference,
            config,
            geometry_config=geometry,
            annealing=annealing,
            use_rl=False,
            rng_seed=args.seed,
        ),
        "ga_rl": HypergraphGARefiner(
            policy,
            reference,
            config,
            geometry_config=geometry,
            annealing=annealing,
            use_rl=True,
            rng_seed=args.seed,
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
                phase="P0U",
                groupflow_used=False,
                source=cases.source,
                policy_sha256=sha256(args.policy),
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
        row = dict(
            group=case.group,
            blocks=int(case.blocks),
            stock={},
            ga_raw={},
            ga_rl={},
        )
        stock_started = time.perf_counter()
        stock_budget = replace(
            _budget(args),
            max_fast_scores=args.stock_fast_scores,
            max_topology_trials=16384,
            seed=args.seed + case.blocks * 1009,
        )
        stock_result = stock.refine(case.problem, case.initial, stock_budget)
        row["stock"] = _record(
            case,
            stock_result,
            time.perf_counter() - stock_started,
        )
        print(json.dumps({"group": case.group, "method": "stock_raw", **row["stock"]}), flush=True)
        for name, refiner in refiners.items():
            method_started = time.perf_counter()
            result = refiner.refine(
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
        rows.append(row)
    if not rows:
        raise RuntimeError("no P0U rows completed")
    methods = ("stock", "ga_raw", "ga_rl")
    aggregate = {
        name: dict(
            weighted_official=score_total(
                [dict(blocks=row["blocks"], value=row[name]["official_cost"]) for row in rows],
                "value",
            ),
            mean_official=float(np.mean([row[name]["official_cost"] for row in rows])),
            wins_vs_ga_raw=int(
                sum(row[name]["official_cost"] < row["ga_raw"]["official_cost"] - 1e-9 for row in rows)
            ),
            ties_vs_ga_raw=int(
                sum(abs(row[name]["official_cost"] - row["ga_raw"]["official_cost"]) <= 1e-9 for row in rows)
            ),
            losses_vs_ga_raw=int(
                sum(row[name]["official_cost"] > row["ga_raw"]["official_cost"] + 1e-9 for row in rows)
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
        skip_count=sum(skipped.values()),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate,
        rows=rows,
    )
    (output / "p0u.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "aggregate": aggregate,
                "skip_count": summary["skip_count"],
                "elapsed_seconds": summary["elapsed_seconds"],
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

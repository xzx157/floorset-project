"""P0T: equal fast-score and LP comparison of relational lookahead RL."""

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
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.models import (
    Regressor,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.features import (
    POST_FEATURES,
    REFERENCE_FEATURES,
)
from project.ml.layout_refinement.experiments.versions.v014_bounded_quality.models import (
    Forest,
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
    load_reference_policy,
    official_metrics,
    score_total,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.q_model import (
    LookaheadQ,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.portfolio import (
    PortfolioConfig,
    PortfolioRefiner,
)
from project.scripts.experiment_store import sha256


POST_MODEL = (
    PROJECT
    / "ml/layout_refinement/experiments/versions/v014_bounded_quality/checkpoints/"
    "post_sizing_forest_20261123.npz"
)


def _budget(args):
    return GuidedSearchBudget(
        max_topology_trials=16384,
        max_fast_scores=2 * args.fast_scores,
        max_expansions=256,
        max_sizing_evaluations=10,
        max_geometry_calls=40,
        max_seconds=args.search_seconds,
        geometry_max_seconds=args.per_lp_seconds,
        seed=args.seed,
    )


def _record(case, result, method, seconds):
    scored = official_metrics(case, result.layout)
    return dict(
        method=method,
        official_cost=float(scored.cost),
        feasible=bool(scored.is_feasible),
        raw_calibrated_cost=float(result.best_cost),
        fast_scores=int(result.fast_scores),
        lp_calls=int(result.lp_calls),
        sizing_evaluations=int(result.sizing_evaluations),
        stop_reason=result.stop_reason,
        elapsed_seconds=float(seconds),
        global_swap=int(result.diagnostics.get("global_swap", 0)),
        global_relocate=int(result.diagnostics.get("global_relocate", 0)),
        shortlist=result.diagnostics.get("shortlist_selection", {}).get("finalists", []),
    )


def _common_models(args):
    policy = load_reference_policy(args.actor)[0]
    reference = Regressor.load(args.reference_model, REFERENCE_FEATURES, "reference")
    post = Forest.load(args.post_model, POST_FEATURES, "post_sizing")
    q_model = LookaheadQ.load(args.q_model)
    return policy, reference, post, q_model


def _search_config(policy, args):
    return SearchConfig(**policy.metadata["search_config"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--actor", type=Path, default=REFERENCE_ACTOR)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--post-model", type=Path, default=POST_MODEL)
    parser.add_argument("--q-model", type=Path, required=True)
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=2)
    parser.add_argument("--fast-scores", type=int, default=512)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--search-seconds", type=float, default=120.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=20261252)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.per_scale, args.fast_scores, args.proposals) < 1:
        parser.error("sample and search counts must be positive")
    if args.search_seconds <= 0 or args.per_lp_seconds <= 0:
        parser.error("time limits must be positive")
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
    policy, reference, post, q_model = _common_models(args)
    geometry = _search_config(policy, args)
    annealing = AnnealingConfig(proposals=args.proposals, lp_trials=4)
    stock = PortfolioRefiner(
        policy,
        reference,
        post,
        None,
        PortfolioConfig(
            stock_fast_scores=args.fast_scores,
            global_fast_scores=0,
            stock_raw_slots=7,
            global_raw_slots=0,
            q_slots=0,
            post_slots=1,
            guided_swaps=32,
        ),
        geometry_config=geometry,
        annealing=annealing,
    )
    stock_q = PortfolioRefiner(
        policy,
        reference,
        post,
        q_model,
        PortfolioConfig(
            stock_fast_scores=args.fast_scores,
            global_fast_scores=0,
            stock_raw_slots=7,
            global_raw_slots=0,
            q_slots=1,
            post_slots=1,
        ),
        geometry_config=geometry,
        annealing=annealing,
    )
    extra_global_q = PortfolioRefiner(
        policy,
        reference,
        post,
        q_model,
        PortfolioConfig(
            stock_fast_scores=args.fast_scores,
            global_fast_scores=args.fast_scores // 2,
            stock_raw_slots=5,
            global_raw_slots=1,
            q_slots=1,
            post_slots=1,
        ),
        geometry_config=geometry,
        annealing=annealing,
    )
    methods = {
        "stock_raw": stock,
        "stock_q": stock_q,
        "extra_global_q": extra_global_q,
    }
    config = dict(
        phase="P0T",
        groupflow_used=False,
        data_source=cases.source,
        actor_sha256=sha256(args.actor),
        reference_model_sha256=sha256(args.reference_model),
        post_model_sha256=sha256(args.post_model),
        q_model_sha256=sha256(args.q_model),
        fast_scores=args.fast_scores,
        target_lp=40,
        proposals=args.proposals,
        search_seconds=args.search_seconds,
        per_lp_seconds=args.per_lp_seconds,
        seed=args.seed,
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
        row = dict(
            group=case.group,
            blocks=int(case.blocks),
            perturb_steps=int(case.perturb_steps),
        )
        for name, refiner in methods.items():
            method_started = time.perf_counter()
            result = refiner.refine(
                case.problem,
                case.initial,
                replace(_budget(args), seed=args.seed + case.blocks * 1009),
            )
            record = _record(
                case,
                result,
                name,
                time.perf_counter() - method_started,
            )
            row[name] = record["official_cost"]
            row[f"{name}_record"] = record
            print(
                json.dumps(
                    {
                        "group": row["group"],
                        "method": name,
                        "cost": record["official_cost"],
                        "fast": record["fast_scores"],
                        "lp": record["lp_calls"],
                        "seconds": record["elapsed_seconds"],
                        "relocate": record["global_relocate"],
                    },
                    allow_nan=False,
                ),
                flush=True,
            )
        rows.append(row)
        print(
            json.dumps(
                {
                    "group": row["group"],
                    "blocks": row["blocks"],
                    **{name: row[name] for name in methods},
                },
                allow_nan=False,
            ),
            flush=True,
        )
    if not rows:
        raise RuntimeError("no P0T rows completed")
    baseline = "stock_raw"
    aggregate = {
        name: dict(
            weighted_official=score_total(
                [dict(blocks=row["blocks"], value=row[name]) for row in rows],
                "value",
            ),
            mean_official=float(np.mean([row[name] for row in rows])),
            wins_vs_stock=int(sum(row[name] < row[baseline] - 1e-9 for row in rows)),
            ties_vs_stock=int(
                sum(abs(row[name] - row[baseline]) <= 1e-9 for row in rows)
            ),
            losses_vs_stock=int(sum(row[name] > row[baseline] + 1e-9 for row in rows)),
            feasible=int(
                sum(bool(row[f"{name}_record"]["feasible"]) for row in rows)
            ),
            max_lp=int(max(row[f"{name}_record"]["lp_calls"] for row in rows)),
            min_lp=int(min(row[f"{name}_record"]["lp_calls"] for row in rows)),
            mean_fast_scores=float(
                np.mean([row[f"{name}_record"]["fast_scores"] for row in rows])
            ),
            mean_seconds=float(
                np.mean([row[f"{name}_record"]["elapsed_seconds"] for row in rows])
            ),
        )
        for name in methods
    }
    summary = dict(
        cases=len(rows),
        per_scale=args.per_scale,
        sample_seed=args.seed,
        skip_count=sum(skipped.values()),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate,
        rows=rows,
    )
    (output / "p0t.json").write_text(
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

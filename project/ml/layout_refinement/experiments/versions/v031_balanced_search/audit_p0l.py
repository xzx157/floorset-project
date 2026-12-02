"""P0L: equal-28-LP diverse expansion and coarse-to-fine finalist audit."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
)
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import (
    AnnealingConfig,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search import (
    GuidedSearchConfig,
)
from project.ml.layout_refinement.experiments.versions.v018_graph_ppo.rollout import (
    graph_rollout,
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
    evaluate_node,
    load_reference_model,
    load_reference_policy,
    official_metrics,
    score_total,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy as StructuralPolicy,
)
from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.environment import (
    CrossMenuEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.guide import (
    CrossMenuGuide,
)
from project.scripts.experiment_store import sha256

from .search import diverse_rollout, full_finalists, screening_finalists


def _guide(policy, reference_model, args):
    return CrossMenuGuide(
        policy,
        reference_model,
        actor_slots=0,
        config=GuidedSearchConfig(use_policy=False, use_prediction=False, finalists=6),
        annealing=AnnealingConfig(proposals=args.proposals, lp_trials=4),
    )


def _prepare(case, guide, args):
    env = CrossMenuEnvironment(
        case.problem,
        case.initial.layout,
        guide.geometry_config.extend_factor,
        guide.reference_model,
        max_depth=guide.config.max_depth,
        feature_period=guide.geometry_config.steps_per_episode,
    )
    initial = evaluate_node(
        case,
        env,
        guide,
        env.root,
        base_seed=args.seed,
        geometry_seconds=args.geometry_seconds,
        per_call_seconds=args.per_lp_seconds,
        lp_limit=4,
        include_official=True,
    )
    if initial["layout"] is None:
        layout = np.asarray(case.initial.layout, dtype=float)
        baseline = float(official_metrics(case, layout).cost)
    else:
        layout = np.asarray(initial["layout"], dtype=float)
        baseline = float(initial["official_cost"])
    env.set_baseline(layout)
    return env, baseline, initial


def _evaluate(case, env, guide, nodes, args, lp_limit):
    return [
        evaluate_node(
            case,
            env,
            guide,
            node,
            base_seed=args.seed,
            geometry_seconds=args.geometry_seconds,
            per_call_seconds=args.per_lp_seconds,
            lp_limit=lp_limit,
            include_official=True,
        )
        for node in nodes
    ]


def _best(initial, records):
    return min(
        [float(initial)]
        + [
            float(record["official_cost"])
            for record in records
            if record["layout"] is not None
        ]
    )


def run_method(
    case,
    policy,
    reference_model,
    args,
    *,
    diverse,
    screening,
    proposal_seed,
):
    guide = _guide(policy, reference_model, args)
    env, baseline, initial = _prepare(case, guide, args)
    if diverse:
        graph = diverse_rollout(
            env,
            guide,
            args.fast_scores,
            proposal_seed=proposal_seed,
        )
    else:
        _, graph = graph_rollout(
            env,
            guide,
            args.fast_scores,
            np.random.default_rng(args.seed),
            stochastic=False,
            proposal_seed=proposal_seed,
        )
    lp_calls = int(initial["new_lp_calls"])
    if screening:
        screened_nodes = screening_finalists(env, args.screen_candidates)
        screened = _evaluate(case, env, guide, screened_nodes, args, 1)
        lp_calls += sum(record["new_lp_calls"] for record in screened)
        valid = [record for record in screened if record["layout"] is not None]
        finalists = sorted(valid, key=lambda record: (record["cost"], record["raw_cost"]))[
            : args.finalists
        ]
        by_topology = {
            repr(node.topology): node
            for node in screened_nodes
        }
        final_nodes = [by_topology[record["topology"]] for record in finalists]
        final_records = _evaluate(case, env, guide, final_nodes, args, 4)
        records = final_records
    else:
        final_nodes = full_finalists(env, args.full_finalists)
        records = _evaluate(case, env, guide, final_nodes, args, 4)
    lp_calls += sum(record["new_lp_calls"] for record in records)
    return dict(
        cost=_best(baseline, records),
        initial=baseline,
        lp_calls=lp_calls,
        graph=graph,
        finalists=len(final_nodes),
    )


def aggregate(rows, methods):
    return {
        method: dict(
            weighted_official=score_total(
                [dict(blocks=row["blocks"], value=row[method]) for row in rows],
                "value",
            ),
            mean=float(np.mean([row[method] for row in rows])),
            wins_vs_current=sum(row[method] < row["current"] - 1e-9 for row in rows),
            ties_vs_current=sum(abs(row[method] - row["current"]) <= 1e-9 for row in rows),
            losses_vs_current=sum(row[method] > row["current"] + 1e-9 for row in rows),
        )
        for method in methods
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--fast-scores", type=int, default=256)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--finalists", type=int, default=4)
    parser.add_argument("--full-finalists", type=int, default=6)
    parser.add_argument("--screen-candidates", type=int, default=8)
    parser.add_argument("--search-seeds", type=int, nargs="+", default=[20261127, 20261128, 20261129])
    parser.add_argument("--geometry-seconds", type=float, default=120.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    if min(args.per_scale, args.fast_scores, args.proposals, args.screen_candidates) < 1:
        parser.error("search and screen counts must be positive")
    if (
        args.finalists < 1
        or args.full_finalists != 6
        or 4 + args.screen_candidates + 4 * args.finalists != 28
    ):
        parser.error("methods must use exactly 28 LP")
    output.mkdir(parents=True)
    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.seed,
    )
    reference_model = load_reference_model(args.reference_model)
    policy = StructuralPolicy.from_v2(load_reference_policy(REFERENCE_ACTOR)[0])
    config = dict(
        phase="P0L",
        groupflow_used=False,
        target_lp=28,
        reference_model_sha256=sha256(args.reference_model),
        reference_actor_sha256=sha256(REFERENCE_ACTOR),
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
    for search_seed in args.search_seeds:
        for position in range(len(cases)):
            try:
                case = cases.case_at(position, np.random.default_rng(args.seed + position))
            except RejectedCase as exc:
                skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
                continue
            proposal_seed = int(search_seed) + int(case.blocks) * 1009
            methods = {}
            for name, diverse, screening in (
                ("current", False, False),
                ("diverse", True, False),
                ("screened", False, True),
                ("diverse_screened", True, True),
            ):
                methods[name] = run_method(
                    replace(case, cache={}),
                    policy,
                    reference_model,
                    args,
                    diverse=diverse,
                    screening=screening,
                    proposal_seed=proposal_seed,
                )
            row = dict(
                group=case.group,
                blocks=case.blocks,
                search_seed=search_seed,
                initial=methods["current"]["initial"],
                current=methods["current"]["cost"],
                diverse=methods["diverse"]["cost"],
                screened=methods["screened"]["cost"],
                diverse_screened=methods["diverse_screened"]["cost"],
                lp_calls={
                    name: value["lp_calls"]
                    for name, value in methods.items()
                },
                graphs={
                    name: value["graph"]
                    for name, value in methods.items()
                },
            )
            rows.append(row)
            print(
                json.dumps(
                    {key: value for key, value in row.items() if key != "graphs"},
                    allow_nan=False,
                ),
                flush=True,
            )
    if not rows:
        raise RuntimeError("no P0L rows completed")
    methods = ("current", "diverse", "screened", "diverse_screened")
    summary = dict(
        config=config,
        pairs=len(rows),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate(rows, methods),
        lp_calls={
            method: sorted({row["lp_calls"][method] for row in rows})
            for method in methods
        },
        rows=rows,
    )
    (output / "p0l.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "aggregate": summary["aggregate"],
                "lp_calls": summary["lp_calls"],
                "elapsed_seconds": summary["elapsed_seconds"],
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

"""P0N: raw graph, Q finalist slot, and full Q-controlled graph."""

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
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    DATA_ROOT,
    DEFAULT_PERTURB_STEPS,
    PROJECT,
    REFERENCE_MODEL,
    ReferenceGraphCases,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    evaluate_node,
    load_reference_model,
    official_metrics,
    score_total,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy,
)
from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.environment import (
    CrossMenuEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.guide import (
    CrossMenuGuide,
)
from project.ml.layout_refinement.experiments.versions.v028_cache_oracle.basket import (
    unique_geometries,
)
from project.scripts.experiment_store import sha256

from .q_model import CandidateQ
from .search import q_finalists, q_rollout, raw_finalists, raw_q_rollout


def _guide(policy, reference_model, *, use_policy):
    return CrossMenuGuide(
        policy,
        reference_model,
        actor_slots=0,
        config=GuidedSearchConfig(
            use_policy=use_policy,
            use_prediction=False,
            finalists=6,
        ),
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


def _evaluate(case, env, guide, nodes, args):
    return [
        evaluate_node(
            case,
            env,
            guide,
            node,
            base_seed=args.seed,
            geometry_seconds=args.geometry_seconds,
            per_call_seconds=args.per_lp_seconds,
            lp_limit=4,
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


def run_case(case, policy, reference_model, q_model, args, *, proposal_seed):
    raw_guide = _guide(policy, reference_model, use_policy=False)
    q_guide = _guide(policy, reference_model, use_policy=True)
    annealing = AnnealingConfig(proposals=args.proposals, lp_trials=4)
    raw_guide.annealing = annealing
    q_guide.annealing = annealing
    raw_case = replace(case, cache={})
    env, baseline, initial = _prepare(raw_case, raw_guide, args)
    raw_graph = raw_q_rollout(
        env,
        raw_guide,
        q_model,
        args.fast_scores,
        proposal_seed=proposal_seed,
        steps=args.steps,
    )
    raw_selected = raw_finalists(env, 6)
    raw_records = _evaluate(raw_case, env, raw_guide, raw_selected, args)
    raw_cost = _best(baseline, raw_records)
    q_final_selected = q_finalists(env, 6, q_slots=1)
    raw_case.cache.clear()
    q_final_records = _evaluate(raw_case, env, raw_guide, q_final_selected, args)
    q_final_cost = _best(baseline, q_final_records)

    q_case = replace(case, cache={})
    env, baseline2, q_initial = _prepare(q_case, q_guide, args)
    q_graph = q_rollout(
        env,
        q_guide,
        q_model,
        args.fast_scores,
        proposal_seed=proposal_seed,
        steps=args.steps,
    )
    q_raw_selected = raw_finalists(env, 6)
    q_raw_records = _evaluate(q_case, env, q_guide, q_raw_selected, args)
    q_search_cost = _best(baseline2, q_raw_records)
    q_selected = q_finalists(env, 6, q_slots=1)
    q_case.cache.clear()
    q_records = _evaluate(q_case, env, q_guide, q_selected, args)
    q_full_cost = _best(baseline2, q_records)

    limited_case = replace(case, cache={})
    env, baseline3, limited_initial = _prepare(limited_case, q_guide, args)
    limited_graph = q_rollout(
        env,
        q_guide,
        q_model,
        args.fast_scores,
        proposal_seed=proposal_seed,
        steps=args.steps,
        q_children=1,
        q_parent_every=8,
        q_frontier_slots=4,
    )
    limited_selected = q_finalists(env, 6, q_slots=1)
    limited_records = _evaluate(limited_case, env, q_guide, limited_selected, args)
    limited_cost = _best(baseline3, limited_records)
    lp_calls = {
        "raw": int(initial["new_lp_calls"]) + sum(record["new_lp_calls"] for record in raw_records),
        "q_final": int(initial["new_lp_calls"]) + sum(record["new_lp_calls"] for record in q_final_records),
        "q_search": int(q_initial["new_lp_calls"]) + sum(record["new_lp_calls"] for record in q_raw_records),
        "q_full": int(q_initial["new_lp_calls"]) + sum(record["new_lp_calls"] for record in q_records),
        "q_limited": int(limited_initial["new_lp_calls"]) + sum(record["new_lp_calls"] for record in limited_records),
    }
    return dict(
        group=case.group,
        blocks=case.blocks,
        proposal_seed=proposal_seed,
        initial=baseline,
        raw=raw_cost,
        q_final=q_final_cost,
        q_search=q_search_cost,
        q_full=q_full_cost,
        q_limited=limited_cost,
        graph_changed=raw_graph["cache_sha256"] != q_graph.get("cache_sha256", ""),
        lp_calls=lp_calls,
        raw_graph=raw_graph,
        q_graph=q_graph,
    )


def aggregate(rows, methods):
    return {
        method: dict(
            weighted_official=score_total(
                [dict(blocks=row["blocks"], value=row[method]) for row in rows],
                "value",
            ),
            mean=float(np.mean([row[method] for row in rows])),
            wins_vs_raw=sum(row[method] < row["raw"] - 1e-9 for row in rows),
            ties_vs_raw=sum(abs(row[method] - row["raw"]) <= 1e-9 for row in rows),
            losses_vs_raw=sum(row[method] > row["raw"] + 1e-9 for row in rows),
        )
        for method in methods
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--q-model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--fast-scores", type=int, default=256)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--geometry-seconds", type=float, default=120.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--proposal-seeds", type=int, nargs="+", default=[20261127, 20261128, 20261129])
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    output.mkdir(parents=True)
    policy = Policy.load(args.checkpoint)
    if policy.metadata.get("groupflow_used") is not False:
        raise ValueError("P0N requires a reference-only Actor")
    q_model = CandidateQ.load(args.q_model)
    reference_model = load_reference_model(args.reference_model)
    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.seed,
    )
    config = dict(
        phase="P0N",
        groupflow_used=False,
        checkpoint_sha256=sha256(args.checkpoint),
        q_model_sha256=sha256(args.q_model),
        reference_model_sha256=sha256(args.reference_model),
    )
    (output / "config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    rows, skipped = [], {}
    started = time.perf_counter()
    for search_seed in args.proposal_seeds:
        for position in range(len(cases)):
            try:
                case = cases.case_at(position, np.random.default_rng(args.seed + position))
            except RejectedCase as exc:
                skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
                continue
            proposal_seed = int(search_seed) + int(case.blocks) * 1009
            row = run_case(
                replace(case, cache={}),
                policy,
                reference_model,
                q_model,
                args,
                proposal_seed=proposal_seed,
            )
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    if not rows:
        raise RuntimeError("no P0N rows completed")
    summary = dict(
        config=config,
        pairs=len(rows),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate(rows, ("raw", "q_final", "q_search", "q_full", "q_limited")),
        graph_changed=sum(row["graph_changed"] for row in rows),
        lp_calls={
            name: sorted({row["lp_calls"][name] for row in rows})
            for name in ("raw", "q_final", "q_search", "q_full", "q_limited")
        },
        rows=rows,
    )
    (output / "p0n.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "aggregate": summary["aggregate"],
                "graph_changed": summary["graph_changed"],
                "lp_calls": summary["lp_calls"],
                "elapsed_seconds": summary["elapsed_seconds"],
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

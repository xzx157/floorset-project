"""P0M: compare current, Actor, linear tail and neural context finalists."""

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
from project.ml.layout_refinement.experiments.versions.v029_tail_supervision.guide import (
    TailAwareGuide,
    TailValueGuide,
)
from project.ml.layout_refinement.experiments.versions.v029_tail_supervision.tail_value import (
    TailValue,
)
from project.scripts.experiment_store import sha256

from .guide import ContextGuide
from .ranker import ContextRanker


def _base_guide(policy, reference_model):
    return CrossMenuGuide(
        policy,
        reference_model,
        actor_slots=0,
        config=GuidedSearchConfig(use_policy=False, use_prediction=False, finalists=6),
    )


def _best(initial, nodes, records):
    return min(
        [float(initial)]
        + [
            float(records[repr(node.topology)]["official_cost"])
            for node in nodes
            if records[repr(node.topology)]["layout"] is not None
        ]
    )


def run_case(case, policy, reference_model, linear, neural, args, *, proposal_seed):
    config = GuidedSearchConfig(use_policy=False, use_prediction=False, finalists=6)
    base = CrossMenuGuide(policy, reference_model, actor_slots=0, config=config)
    actor = TailAwareGuide(
        policy,
        reference_model,
        actor_slots=1,
        tail_start=args.tail_start,
        tail_end=args.tail_end,
        config=config,
    )
    linear_guide = TailValueGuide(
        policy,
        reference_model,
        linear,
        actor_slots=1,
        tail_start=args.tail_start,
        tail_end=args.tail_end,
        config=config,
    )
    neural_one = ContextGuide(
        policy,
        reference_model,
        neural,
        actor_slots=1,
        tail_start=args.tail_start,
        tail_end=args.tail_end,
        config=config,
    )
    neural_two = ContextGuide(
        policy,
        reference_model,
        neural,
        actor_slots=2,
        tail_start=args.tail_start,
        tail_end=args.tail_end,
        config=config,
    )
    guides = dict(
        current=base,
        actor=actor,
        linear=linear_guide,
        neural1=neural_one,
        neural2=neural_two,
    )
    annealing = AnnealingConfig(proposals=args.proposals, lp_trials=4)
    for guide in guides.values():
        guide.annealing = annealing
    env = CrossMenuEnvironment(
        case.problem,
        case.initial.layout,
        base.geometry_config.extend_factor,
        reference_model,
        max_depth=base.config.max_depth,
        feature_period=base.geometry_config.steps_per_episode,
    )
    initial = evaluate_node(
        case,
        env,
        base,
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
    _, graph = graph_rollout(
        env,
        base,
        args.fast_scores,
        np.random.default_rng(args.seed),
        stochastic=False,
        proposal_seed=proposal_seed,
    )
    nodes = unique_geometries(env)
    selected = {name: guide._shortlist(env, 6) for name, guide in guides.items()}
    union = {}
    for values in selected.values():
        for node in values:
            union.setdefault(repr(node.topology), node)
    records = {
        key: evaluate_node(
            case,
            env,
            base,
            node,
            base_seed=args.seed,
            geometry_seconds=args.geometry_seconds,
            per_call_seconds=args.per_lp_seconds,
            lp_limit=4,
            include_official=True,
        )
        for key, node in union.items()
    }
    row = dict(
        group=case.group,
        blocks=case.blocks,
        proposal_seed=proposal_seed,
        initial=baseline,
        current=_best(baseline, selected["current"], records),
        actor=_best(baseline, selected["actor"], records),
        linear=_best(baseline, selected["linear"], records),
        neural1=_best(baseline, selected["neural1"], records),
        neural2=_best(baseline, selected["neural2"], records),
        changed={
            name: {repr(node.topology) for node in values}
            != {repr(node.topology) for node in selected["current"]}
            for name, values in selected.items()
            if name != "current"
        },
        evaluated=len(records),
        lp_calls=sum(record["new_lp_calls"] for record in records.values()),
        graph=graph,
    )
    return row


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
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--linear-model", type=Path, required=True)
    parser.add_argument("--neural-model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--fast-scores", type=int, default=256)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--tail-start", type=int, default=6)
    parser.add_argument("--tail-end", type=int, default=128)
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
        raise ValueError("P0M requires reference-only models")
    linear = TailValue.load(args.linear_model)
    neural = ContextRanker.load(args.neural_model)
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
        phase="P0M",
        groupflow_used=False,
        checkpoint_sha256=sha256(args.checkpoint),
        linear_model_sha256=sha256(args.linear_model),
        neural_model_sha256=sha256(args.neural_model),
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
                linear,
                neural,
                args,
                proposal_seed=proposal_seed,
            )
            rows.append(row)
            print(
                json.dumps(
                    {key: value for key, value in row.items() if key != "graph"},
                    allow_nan=False,
                ),
                flush=True,
            )
    if not rows:
        raise RuntimeError("no P0M rows completed")
    methods = ("current", "actor", "linear", "neural1", "neural2")
    summary = dict(
        config=config,
        pairs=len(rows),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate(rows, methods),
        changed={
            method: sum(row["changed"][method] for row in rows)
            for method in methods[1:]
        },
        rows=rows,
    )
    (output / "p0m.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "aggregate": summary["aggregate"],
                "changed": summary["changed"],
                "elapsed_seconds": summary["elapsed_seconds"],
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

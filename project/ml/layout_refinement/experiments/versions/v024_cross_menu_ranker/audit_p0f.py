"""P0F: raw, local ranking, and cross-menu finalist ranking."""

import argparse
from pathlib import Path
import json
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
)
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import (
    Policy as V2Policy,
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
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.audit_p0d import (
    run_v2,
    run_v3,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy,
)

from .environment import CrossMenuEnvironment
from .guide import CrossMenuGuide, HybridGuide


def aggregate(rows, methods):
    return {
        method: dict(
            weighted_official=score_total(
                [dict(blocks=row["blocks"], value=row[method]) for row in rows],
                "value",
            ),
            mean=float(np.mean([row[method] for row in rows])),
            wins_vs_initial=sum(row[method] < row["initial"] - 1e-9 for row in rows),
        )
        for method in methods
    }


def run_cross(case, policy, reference_model, args, *, actor_slots, proposal_seed):
    guide = CrossMenuGuide(policy, reference_model, actor_slots=actor_slots)
    guide.annealing = guide.annealing.__class__(proposals=args.proposals, lp_trials=4)
    env = CrossMenuEnvironment(
        case.problem,
        case.initial.layout,
        guide.geometry_config.extend_factor,
        reference_model,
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
        baseline_official = float(official_metrics(case, layout).cost)
    else:
        layout = np.asarray(initial["layout"], dtype=float)
        baseline_official = float(initial["official_cost"])
    env.set_baseline(layout)
    _, graph = graph_rollout(
        env,
        guide,
        args.fast_scores,
        np.random.default_rng(args.seed),
        stochastic=False,
        proposal_seed=proposal_seed,
    )
    nodes = guide._shortlist(env, 6)
    records = [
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
    selected = min(
        [baseline_official]
        + [record["official_cost"] for record in records if record["layout"] is not None]
    )
    return dict(initial=baseline_official, selected=selected, graph=graph, records=records)


def run_hybrid(case, local_policy, cross_policy, reference_model, args, proposal_seed):
    guide = HybridGuide(local_policy, reference_model, cross_policy)
    guide.annealing = guide.annealing.__class__(proposals=args.proposals, lp_trials=4)
    env = CrossMenuEnvironment(
        case.problem,
        case.initial.layout,
        guide.geometry_config.extend_factor,
        reference_model,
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
        baseline_official = float(official_metrics(case, layout).cost)
    else:
        layout = np.asarray(initial["layout"], dtype=float)
        baseline_official = float(initial["official_cost"])
    env.set_baseline(layout)
    _, graph = graph_rollout(
        env,
        guide,
        args.fast_scores,
        np.random.default_rng(args.seed),
        stochastic=False,
        proposal_seed=proposal_seed,
    )
    nodes = guide._shortlist(env, 6)
    records = [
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
    selected = min(
        [baseline_official]
        + [record["official_cost"] for record in records if record["layout"] is not None]
    )
    return dict(initial=baseline_official, selected=selected, graph=graph, records=records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-checkpoint", type=Path, required=True)
    parser.add_argument("--local-checkpoint", type=Path, required=True)
    parser.add_argument("--cross-checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--fast-scores", type=int, default=256)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--geometry-seconds", type=float, default=60.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261127, 20261128, 20261129])
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    output.mkdir(parents=True)
    old_policy = V2Policy.load(args.old_checkpoint)
    local_policy = Policy.load(args.local_checkpoint)
    cross_policy = Policy.load(args.cross_checkpoint)
    for policy in (old_policy, local_policy, cross_policy):
        if policy.metadata.get("groupflow_used") is not False:
            raise ValueError("P0F requires reference-only checkpoints")
    reference_model = load_reference_model(args.reference_model)
    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.seed,
    )
    started = time.perf_counter()
    rows, skipped = [], {}
    for search_seed in args.seeds:
        for position in range(len(cases)):
            try:
                case = cases.case_at(position, np.random.default_rng(args.seed + position))
            except RejectedCase as exc:
                skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
                continue
            proposal_seed = int(search_seed) + int(case.blocks) * 1009
            raw = run_v2(case, old_policy, reference_model, args, use_policy=False, proposal_seed=proposal_seed)
            local = run_v3(case, local_policy, reference_model, args, proposal_seed)
            cross1 = run_cross(case, cross_policy, reference_model, args, actor_slots=1, proposal_seed=proposal_seed)
            cross2 = run_cross(case, cross_policy, reference_model, args, actor_slots=2, proposal_seed=proposal_seed)
            hybrid = run_hybrid(case, local_policy, cross_policy, reference_model, args, proposal_seed)
            row = dict(
                group=case.group,
                blocks=case.blocks,
                seed=search_seed,
                initial=raw["initial"],
                raw=raw["selected"],
                local_actor=local["selected"],
                cross_actor_1=cross1["selected"],
                cross_actor_2=cross2["selected"],
                hybrid=hybrid["selected"],
                graph_changed={
                    "local_actor": raw["graph"]["cache_sha256"] != local["graph"]["cache_sha256"],
                    "cross_actor_1": raw["graph"]["cache_sha256"] != cross1["graph"]["cache_sha256"],
                    "cross_actor_2": raw["graph"]["cache_sha256"] != cross2["graph"]["cache_sha256"],
                    "hybrid": raw["graph"]["cache_sha256"] != hybrid["graph"]["cache_sha256"],
                },
                new_lp_calls={"raw": 28, "local_actor": 28, "cross_actor_1": 28, "cross_actor_2": 28, "hybrid": 28},
                graph={
                    "raw": raw["graph"],
                    "local_actor": local["graph"],
                    "cross_actor_1": cross1["graph"],
                    "cross_actor_2": cross2["graph"],
                    "hybrid": hybrid["graph"],
                },
            )
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    if not rows:
        raise RuntimeError("no P0F rows completed")
    methods = ("raw", "local_actor", "cross_actor_1", "cross_actor_2", "hybrid")
    summary = dict(
        pairs=len(rows),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate(rows, methods),
        graph_changed={
            key: sum(row["graph_changed"][key] for row in rows)
            for key in ("local_actor", "cross_actor_1", "cross_actor_2", "hybrid")
        },
        rows=rows,
    )
    (output / "p0f.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"aggregate": summary["aggregate"], "elapsed_seconds": summary["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()

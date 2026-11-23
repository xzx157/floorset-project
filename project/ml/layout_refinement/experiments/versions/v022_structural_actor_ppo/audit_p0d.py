"""P0D: fixed-work raw, old Actor, and structural Actor comparison."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import (
    Policy as V2Policy,
)
from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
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
    make_guide,
    official_metrics,
    prepare_case,
    score_total,
    with_annealing,
)
from project.scripts.experiment_store import sha256

from .guide import StructuralGuide
from .observation import Policy, StructuralEnvironment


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


def run_v2(case, policy, reference_model, args, *, use_policy, proposal_seed):
    guide = make_guide(policy, reference_model, use_policy=use_policy, finalists=6)
    with_annealing(guide, proposals=args.proposals, lp_trials=4)
    prepared = prepare_case(
        replace(case, cache={}),
        guide,
        base_seed=args.seed,
        geometry_seconds=args.geometry_seconds,
        per_call_seconds=args.per_lp_seconds,
        lp_limit=4,
        include_official=True,
    )
    _, graph = graph_rollout(
        prepared.env,
        guide,
        args.fast_scores,
        np.random.default_rng(args.seed),
        stochastic=False,
        proposal_seed=proposal_seed,
    )
    nodes = guide._shortlist(prepared.env, 6)
    records = [
        evaluate_node(
            prepared.case,
            prepared.env,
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
        [prepared.baseline_official]
        + [record["official_cost"] for record in records if record["layout"] is not None]
    )
    return dict(initial=prepared.baseline_official, selected=selected, graph=graph, records=records)


def run_v3(case, policy, reference_model, args, proposal_seed):
    guide = StructuralGuide(policy, reference_model)
    guide.annealing = guide.annealing.__class__(proposals=args.proposals, lp_trials=4)
    env = StructuralEnvironment(
        case.problem,
        case.initial.layout,
        guide.geometry_config.extend_factor,
        reference_model,
        max_depth=guide.config.max_depth,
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
        baseline_layout = np.asarray(case.initial.layout, dtype=float)
        baseline_cost = float(env.objective.measure(baseline_layout)[0])
        baseline_official = float(official_metrics(case, baseline_layout).cost)
    else:
        baseline_layout = np.asarray(initial["layout"], dtype=float)
        baseline_cost = float(initial["cost"])
        baseline_official = float(initial["official_cost"])
    env.set_baseline(baseline_layout)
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
    return dict(initial=baseline_official, baseline_cost=baseline_cost, selected=selected, graph=graph, records=records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-checkpoint", type=Path, required=True)
    parser.add_argument("--new-checkpoint", type=Path, required=True)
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
    new_policy = Policy.load(args.new_checkpoint)
    if old_policy.metadata.get("groupflow_used") is not False or new_policy.metadata.get("groupflow_used") is not False:
        raise ValueError("P0D requires reference-only checkpoints")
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
        phase="P0D",
        old_checkpoint_sha256=sha256(args.old_checkpoint),
        new_checkpoint_sha256=sha256(args.new_checkpoint),
        reference_model_sha256=sha256(args.reference_model),
        data_source=cases.source,
        groupflow_used=False,
        observation_schema=Policy.format,
        arguments={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    )
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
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
            raw = run_v2(
                case,
                old_policy,
                reference_model,
                args,
                use_policy=False,
                proposal_seed=proposal_seed,
            )
            old = run_v2(
                case,
                old_policy,
                reference_model,
                args,
                use_policy=True,
                proposal_seed=proposal_seed,
            )
            new = run_v3(case, new_policy, reference_model, args, proposal_seed)
            row = dict(
                group=case.group,
                blocks=case.blocks,
                seed=search_seed,
                initial=raw["initial"],
                raw=raw["selected"],
                old_actor=old["selected"],
                new_actor=new["selected"],
                graph_changed={
                    "old_actor": raw["graph"]["cache_sha256"] != old["graph"]["cache_sha256"],
                    "new_actor": raw["graph"]["cache_sha256"] != new["graph"]["cache_sha256"],
                },
                new_lp_calls={
                    "raw": 4 + 24,
                    "old_actor": 4 + 24,
                    "new_actor": 4 + 24,
                },
                graph={"raw": raw["graph"], "old_actor": old["graph"], "new_actor": new["graph"]},
            )
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    if not rows:
        raise RuntimeError("no P0D rows completed")
    summary = dict(
        config=config,
        pairs=len(rows),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate(rows, ("raw", "old_actor", "new_actor")),
        graph_changed={
            key: sum(row["graph_changed"][key] for row in rows)
            for key in ("old_actor", "new_actor")
        },
        rows=rows,
    )
    (output / "p0d.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"aggregate": summary["aggregate"], "elapsed_seconds": summary["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()

"""P0G: compare 1/2/3 finalist slots for the same local pairwise Actor."""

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
    aggregate,
    run_v2,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.guide import StructuralGuide
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy,
    StructuralEnvironment,
)

from .guide import MultiSlotGuide


def run_slots(case, policy, reference_model, args, *, slots, proposal_seed):
    guide = MultiSlotGuide(policy, reference_model, actor_slots=slots)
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
        layout = np.asarray(case.initial.layout, dtype=float)
        baseline = float(official_metrics(case, layout).cost)
    else:
        layout = np.asarray(initial["layout"], dtype=float)
        baseline = float(initial["official_cost"])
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
        [baseline] + [record["official_cost"] for record in records if record["layout"] is not None]
    )
    return dict(initial=baseline, selected=selected, graph=graph)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-checkpoint", type=Path, required=True)
    parser.add_argument("--actor-checkpoint", type=Path, required=True)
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
    old = V2Policy.load(args.old_checkpoint)
    actor = Policy.load(args.actor_checkpoint)
    if actor.metadata.get("groupflow_used") is not False:
        raise ValueError("P0G requires a reference-only Actor")
    reference_model = load_reference_model(args.reference_model)
    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.seed,
    )
    rows, skipped = [], {}
    started = time.perf_counter()
    for search_seed in args.seeds:
        for position in range(len(cases)):
            try:
                case = cases.case_at(position, np.random.default_rng(args.seed + position))
            except RejectedCase as exc:
                skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
                continue
            proposal_seed = int(search_seed) + int(case.blocks) * 1009
            raw = run_v2(case, old, reference_model, args, use_policy=False, proposal_seed=proposal_seed)
            slot_results = {
                f"slot_{slots}": run_slots(
                    case,
                    actor,
                    reference_model,
                    args,
                    slots=slots,
                    proposal_seed=proposal_seed,
                )
                for slots in (1, 2, 3)
            }
            row = dict(
                group=case.group,
                blocks=case.blocks,
                seed=search_seed,
                initial=raw["initial"],
                raw=raw["selected"],
                **{name: result["selected"] for name, result in slot_results.items()},
                graph_changed={
                    name: raw["graph"]["cache_sha256"] != result["graph"]["cache_sha256"]
                    for name, result in slot_results.items()
                },
                new_lp_calls={name: 28 for name in ("raw", "slot_1", "slot_2", "slot_3")},
                graph={"raw": raw["graph"], **{name: result["graph"] for name, result in slot_results.items()}},
            )
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    if not rows:
        raise RuntimeError("no P0G rows completed")
    methods = ("raw", "slot_1", "slot_2", "slot_3")
    summary = dict(
        pairs=len(rows),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate(rows, methods),
        graph_changed={name: sum(row["graph_changed"][name] for row in rows) for name in methods[1:]},
        rows=rows,
    )
    (output / "p0g.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"aggregate": summary["aggregate"], "elapsed_seconds": summary["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()

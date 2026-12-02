"""P0Q: compare beam search with long raw/Q local walks on GroupFlow starts."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.cases import (
    GroupFlowCases,
)
from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.validate import (
    selected_cases,
)
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import (
    AnnealingConfig,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search import (
    GuidedSearchConfig,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    PROJECT,
    REFERENCE_MODEL,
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
from project.ml.layout_refinement.experiments.versions.v030_control_baselines.audit_p0k import (
    priority_search,
)
from project.ml.layout_refinement.experiments.versions.v033_replay_q.q_model import CandidateQ
from project.ml.layout_refinement.experiments.versions.v034_groupflow_scale.audit_p0o import (
    GroupFlowGraphCase,
)
from project.scripts.experiment_store import sha256

from .walk import finalists, local_walk


def _guide(policy, reference_model, q_model=None):
    guide = CrossMenuGuide(
        policy,
        reference_model,
        actor_slots=0,
        config=GuidedSearchConfig(use_policy=False, use_prediction=False, finalists=6),
        annealing=AnnealingConfig(proposals=32, lp_trials=4),
    )
    guide.q_model = q_model
    return guide


def run_walk(case, policy, reference_model, q_model, args, mode):
    work = replace(case, cache={})
    guide = _guide(policy, reference_model, q_model)
    env = CrossMenuEnvironment(
        work.problem,
        work.initial.layout,
        guide.geometry_config.extend_factor,
        reference_model,
        max_depth=guide.config.max_depth,
        feature_period=guide.geometry_config.steps_per_episode,
    )
    initial = evaluate_node(
        work,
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
        layout = np.asarray(work.initial.layout, dtype=float)
        baseline = float(official_metrics(work, layout).cost)
    else:
        layout = np.asarray(initial["layout"], dtype=float)
        baseline = float(initial["official_cost"])
    env.set_baseline(layout)
    graph = local_walk(
        env,
        guide,
        mode=mode,
        steps=args.steps,
        menu_size=args.menu_size,
        fast_limit=args.fast_scores,
        seed=args.seed + work.blocks * 1009,
        q_accept_threshold=args.q_accept_threshold,
    )
    nodes = finalists(env, 6)
    records = [
        evaluate_node(
            work,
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
    cost = min(
        [baseline]
        + [
            float(record["official_cost"])
            for record in records
            if record["layout"] is not None
        ]
    )
    return dict(
        cost=cost,
        lp_calls=int(initial["new_lp_calls"]) + sum(record["new_lp_calls"] for record in records),
        graph=graph,
    )


def run_same_budget_beam(case, policy, reference_model, args):
    args._policy = policy
    result = priority_search(
        replace(case, cache={}),
        reference_model,
        args,
        proposal_seed=args.seed + case.blocks * 1009,
        use_policy=False,
    )
    return dict(cost=result["cost"], lp_calls=result["lp_calls"], graph=result["graph"])


def aggregate(rows, methods):
    result = {
        method: dict(
            weighted_official=score_total(
                [dict(blocks=row["blocks"], value=row[method]) for row in rows],
                "value",
            ),
            mean=float(np.mean([row[method] for row in rows])),
            wins_vs_beam=sum(row[method] < row["beam"] - 1e-9 for row in rows),
            ties_vs_beam=sum(abs(row[method] - row["beam"]) <= 1e-9 for row in rows),
            losses_vs_beam=sum(row[method] > row["beam"] + 1e-9 for row in rows),
            wins_vs_groupflow=sum(row[method] < row["groupflow"] - 1e-9 for row in rows),
            ties_vs_groupflow=sum(abs(row[method] - row["groupflow"]) <= 1e-9 for row in rows),
            losses_vs_groupflow=sum(row[method] > row["groupflow"] + 1e-9 for row in rows),
        )
        for method in methods
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--q-model", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--sample-seed", type=int, default=20261125)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--menu-size", type=int, default=16)
    parser.add_argument("--fast-scores", type=int, default=256)
    parser.add_argument("--q-accept-threshold", type=float, default=4.)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("raw", "q", "q_gated", "beam_same_budget"),
        default=("raw", "q", "q_gated"),
        help="walk variants to evaluate",
    )
    parser.add_argument("--geometry-seconds", type=float, default=120.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=20261260)
    parser.add_argument("--target-lp", type=int, default=28)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    if args.target_lp != 28 or args.steps < 1:
        parser.error("P0Q requires 28 final LP and positive walk length")
    if not np.isfinite(args.q_accept_threshold):
        parser.error("Q acceptance threshold must be finite")
    args.methods = tuple(dict.fromkeys(args.methods))

    def method_key(mode):
        return mode if mode == "beam_same_budget" else f"walk_{mode}"
    output.mkdir(parents=True)
    baseline = json.loads(args.baseline_report.read_text(encoding="utf-8"))
    baseline_rows = {row["group"]: row for row in baseline["rows"]}
    groups = GroupFlowCases(args.internal_data, "validation")
    policy = Policy.load(args.checkpoint)
    if policy.metadata.get("groupflow_used") is not False:
        raise ValueError("P0Q Actor must record groupflow_used=false")
    q_model = CandidateQ.load(args.q_model)
    reference_model = load_reference_model(args.reference_model)
    rows = []
    started = time.perf_counter()
    for shard_id, index in selected_cases(groups.data, args.per_scale, args.sample_seed):
        inputs, _ = groups.solve_inputs(shard_id, index)
        from project.ml.layout_refinement.geometry import ProblemInput

        problem = ProblemInput.from_solve(*inputs)
        initial = groups.initial(inputs)
        initial = replace(initial, layout=np.asarray(initial.layout, dtype=float))
        metrics = groups.data.shards[shard_id][6][index].reshape(-1).numpy().copy()
        group = f"{groups.data.records[shard_id]['sha256'][:16]}:{index}"
        case = GroupFlowGraphCase(
            group=group,
            blocks=int(problem.block_count),
            problem=problem,
            initial=initial,
            target_metrics=metrics,
        )
        reference = baseline_rows[group]
        row = dict(
            group=group,
            blocks=problem.block_count,
            groupflow=reference["groupflow"],
            beam=reference["topology_raw"],
        )
        for mode in args.methods:
            if mode == "beam_same_budget":
                result = run_same_budget_beam(
                    case,
                    policy,
                    reference_model,
                    args,
                )
            else:
                result = run_walk(case, policy, reference_model, q_model, args, mode)
            row[method_key(mode)] = result["cost"]
            row[f"{mode}_lp_calls"] = result["lp_calls"]
            row[f"{mode}_graph"] = result["graph"]
        rows.append(row)
        print(
            json.dumps(
                {
                    key: value
                    for key, value in row.items()
                    if not key.endswith("_graph")
                },
                allow_nan=False,
            ),
            flush=True,
        )
    if not rows:
        raise RuntimeError("no P0Q rows completed")
    summary = dict(
        cases=len(rows),
        per_scale=args.per_scale,
        sample_seed=args.sample_seed,
        steps=args.steps,
        menu_size=args.menu_size,
        fast_scores=args.fast_scores,
        q_accept_threshold=args.q_accept_threshold,
        methods=list(args.methods),
        target_lp=args.target_lp,
        aggregate=aggregate(
            rows,
            ("groupflow", "beam")
            + tuple(method_key(mode) for mode in args.methods),
        ),
        elapsed_seconds=time.perf_counter() - started,
        rows=rows,
    )
    (output / "p0q.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {"aggregate": summary["aggregate"], "elapsed_seconds": summary["elapsed_seconds"]},
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

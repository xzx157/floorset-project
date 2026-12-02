"""P0O: compare GroupFlow starts with equal-LP topology and Q controls."""

import argparse
from dataclasses import dataclass, field, replace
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
    sizing_only,
)
from project.ml.layout_refinement.experiments.versions.v033_replay_q.q_model import CandidateQ
from project.ml.layout_refinement.experiments.versions.v033_replay_q.search import (
    q_finalists,
    q_rollout,
)
from project.scripts.experiment_store import sha256


@dataclass
class GroupFlowGraphCase:
    group: str
    blocks: int
    problem: object
    initial: object
    target_metrics: np.ndarray
    cache: dict = field(default_factory=dict)


def _limited_q(case, policy, reference_model, q_model, args, proposal_seed):
    guide = CrossMenuGuide(
        policy,
        reference_model,
        actor_slots=0,
        config=GuidedSearchConfig(
            use_policy=True,
            use_prediction=False,
            finalists=6,
        ),
        annealing=AnnealingConfig(proposals=args.proposals, lp_trials=4),
    )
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
        baseline = float(official_metrics(case, layout).cost)
    else:
        layout = np.asarray(initial["layout"], dtype=float)
        baseline = float(initial["official_cost"])
    env.set_baseline(layout)
    graph = q_rollout(
        env,
        guide,
        q_model,
        args.fast_scores,
        proposal_seed=proposal_seed,
        steps=args.steps,
        q_children=1,
        q_parent_every=8,
        q_frontier_slots=4,
    )
    nodes = q_finalists(env, 6, q_slots=1)
    case.cache.clear()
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


def aggregate(rows):
    methods = ("groupflow", "fixed_sizing", "topology_raw", "q_limited")
    result = {
        method: dict(
            weighted_official=score_total(
                [dict(blocks=row["blocks"], value=row[method]) for row in rows],
                "value",
            ),
            mean=float(np.mean([row[method] for row in rows])),
            feasible=sum(row["feasible"][method] for row in rows),
            wins_vs_groupflow=sum(row[method] < row["groupflow"] - 1e-9 for row in rows),
            ties_vs_groupflow=sum(abs(row[method] - row["groupflow"]) <= 1e-9 for row in rows),
            losses_vs_groupflow=sum(row[method] > row["groupflow"] + 1e-9 for row in rows),
            wins_vs_topology_raw=sum(row[method] < row["topology_raw"] - 1e-9 for row in rows),
            ties_vs_topology_raw=sum(abs(row[method] - row["topology_raw"]) <= 1e-9 for row in rows),
            losses_vs_topology_raw=sum(row[method] > row["topology_raw"] + 1e-9 for row in rows),
        )
        for method in methods
    }
    result["lp_calls"] = {
        method: sorted({row["lp_calls"][method] for row in rows})
        for method in methods
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--q-model", type=Path, required=True)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=8)
    parser.add_argument("--sample-seed", type=int, default=20261125)
    parser.add_argument("--fast-scores", type=int, default=256)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--geometry-seconds", type=float, default=120.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--target-lp", type=int, default=28)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    if args.target_lp != 28 or args.per_scale < 1:
        parser.error("P0O is defined with positive per-scale count and exactly 28 LP")
    output.mkdir(parents=True)
    groups = GroupFlowCases(args.internal_data, "validation")
    policy = Policy.load(args.checkpoint)
    if policy.metadata.get("groupflow_used") is not False:
        raise ValueError("P0O Actor must record groupflow_used=false")
    q_model = CandidateQ.load(args.q_model)
    reference_model = load_reference_model(args.reference_model)
    args._policy = policy
    rows = []
    started = time.perf_counter()
    for shard_id, index in selected_cases(groups.data, args.per_scale, args.sample_seed):
        inputs, _ = groups.solve_inputs(shard_id, index)
        initial = groups.initial(inputs)
        initial = replace(
            initial,
            layout=np.asarray(initial.layout, dtype=float),
        )
        from project.ml.layout_refinement.geometry import ProblemInput

        problem = ProblemInput.from_solve(*inputs)
        metrics = groups.data.shards[shard_id][6][index].reshape(-1).numpy().copy()
        case = GroupFlowGraphCase(
            group=f"{groups.data.records[shard_id]['sha256'][:16]}:{index}",
            blocks=int(problem.block_count),
            problem=problem,
            initial=initial,
            target_metrics=metrics,
        )
        groupflow_score = official_metrics(case, np.asarray(initial.layout, dtype=float))
        fixed = sizing_only(replace(case, cache={}), reference_model, args)
        raw = priority_search(
            replace(case, cache={}),
            reference_model,
            args,
            proposal_seed=args.seed + case.blocks * 1009,
            use_policy=False,
        )
        limited = _limited_q(
            replace(case, cache={}),
            policy,
            reference_model,
            q_model,
            args,
            args.seed + case.blocks * 1009,
        )
        row = dict(
            group=case.group,
            blocks=case.blocks,
            groupflow=float(groupflow_score.cost),
            fixed_sizing=fixed["cost"],
            topology_raw=raw["cost"],
            q_limited=limited["cost"],
            feasible=dict(
                groupflow=bool(groupflow_score.is_feasible),
                fixed_sizing=True,
                topology_raw=True,
                q_limited=True,
            ),
            lp_calls=dict(
                groupflow=0,
                fixed_sizing=fixed["lp_calls"],
                topology_raw=raw["lp_calls"],
                q_limited=limited["lp_calls"],
            ),
        )
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    if not rows:
        raise RuntimeError("no P0O rows completed")
    summary = dict(
        cases=len(rows),
        per_scale=args.per_scale,
        sample_seed=args.sample_seed,
        source=groups.source,
        checkpoint_sha256=sha256(args.checkpoint),
        q_model_sha256=sha256(args.q_model),
        reference_model_sha256=sha256(args.reference_model),
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate(rows),
        rows=rows,
    )
    (output / "p0o.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "aggregate": summary["aggregate"],
                "elapsed_seconds": summary["elapsed_seconds"],
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

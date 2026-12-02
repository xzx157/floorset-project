"""Train v3 structural Actor against the no-Actor raw frontier margin."""

import argparse
from dataclasses import asdict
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
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import (
    PPOTrainer,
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
)
from project.scripts.experiment_store import sha256

from .guide import StructuralGuide
from .observation import (
    MENU_FEATURES,
    MOVE_FEATURES,
    OBSERVATION_SCHEMA,
    Policy,
    StructuralEnvironment,
    marginal_reward,
)


def prepare_case(case, guide, *, base_seed, geometry_seconds, per_call_seconds, lp_limit):
    env = StructuralEnvironment(
        case.problem,
        case.initial.layout,
        guide.geometry_config.extend_factor,
        guide.reference_model,
        max_depth=guide.config.max_depth,
    )
    initial = evaluate_node(
        case,
        env,
        guide,
        env.root,
        base_seed=base_seed,
        geometry_seconds=geometry_seconds,
        per_call_seconds=per_call_seconds,
        lp_limit=lp_limit,
        include_official=False,
    )
    if initial["layout"] is None:
        layout = np.asarray(case.initial.layout, dtype=float).copy()
        cost = float(env.objective.measure(layout)[0])
    else:
        layout = np.asarray(initial["layout"], dtype=float)
        cost = float(initial["cost"])
    env.set_baseline(layout)
    return env, layout, cost, initial


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-actor", type=Path, default=REFERENCE_ACTOR)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--graphs-per-update", type=int, default=2)
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--perturb-steps", type=int, nargs="+", default=DEFAULT_PERTURB_STEPS)
    parser.add_argument("--fast-scores", type=int, default=256)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--lp-trials", type=int, default=4)
    parser.add_argument("--geometry-seconds", type=float, default=60.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--learning-rate", type=float, default=.0003)
    parser.add_argument("--entropy", type=float, default=.01)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)
    if min(args.updates, args.graphs_per_update, args.per_scale, args.fast_scores, args.proposals, args.lp_trials) < 1:
        parser.error("training and search counts must be positive")
    if args.updates < 3 or args.graphs_per_update < 2:
        parser.error("use at least 3 updates and 2 graphs per update")
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    output.mkdir(parents=True)

    parent, parent_sha256 = load_reference_policy(args.reference_actor)
    policy = Policy.from_v2(parent)
    reference_model = load_reference_model(args.reference_model)
    config = SearchConfig(**policy.metadata.get("search_config", {}))
    guide = StructuralGuide(
        policy,
        reference_model,
        config=None,
        geometry_config=config,
    )
    guide.annealing = guide.annealing.__class__(
        proposals=args.proposals,
        lp_trials=args.lp_trials,
    )
    trainer = PPOTrainer(policy, args.seed, rate=args.learning_rate, entropy=args.entropy)
    cases = ReferenceGraphCases(
        args.data,
        "training",
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=args.perturb_steps,
        sample_seed=args.seed,
    )
    rng = np.random.default_rng(args.seed)
    metadata = dict(
        policy.metadata,
        training_version="v022_structural_actor_ppo",
        initial_source="reference",
        groupflow_used=False,
        observation_schema=OBSERVATION_SCHEMA,
        move_features=MOVE_FEATURES,
        menu_features=MENU_FEATURES,
        reward_target="marginal_log_cost_over_no_actor_raw_frontier",
        parent_sha256=parent_sha256,
        reference_model_sha256=sha256(args.reference_model),
        data_source=cases.source,
        seed=args.seed,
        learning_rate=args.learning_rate,
        entropy=args.entropy,
        fast_scores=args.fast_scores,
        geometry_config=asdict(guide.geometry_config),
        annealing=asdict(guide.annealing),
        source_sha256={
            path.name: sha256(path)
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
    )
    policy.save(output / "initial.npz", metadata)
    (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    history = []
    total_graphs = 0
    total_lp = 0
    cursor = 0
    for update in range(1, args.updates + 1):
        started = time.perf_counter()
        batch, rows = [], []
        for _ in range(args.graphs_per_update):
            case = None
            for _attempt in range(8):
                try:
                    case = cases.case_at(cursor, rng)
                except RejectedCase:
                    cursor += 1
                    continue
                cursor += 1
                break
            if case is None:
                raise RuntimeError("failed to materialize a structural reference case")
            env, baseline_layout, baseline_cost, initial = prepare_case(
                case,
                guide,
                base_seed=args.seed + total_graphs,
                geometry_seconds=args.geometry_seconds,
                per_call_seconds=args.per_lp_seconds,
                lp_limit=args.lp_trials,
            )
            path, graph = graph_rollout(
                env,
                guide,
                args.fast_scores,
                rng,
                stochastic=True,
                proposal_seed=int(rng.integers(2**31 - 1)),
            )
            if not path:
                raise RuntimeError(f"graph produced no ranking transitions for {case.group}")
            raw_nodes = guide.raw_shortlist(env, guide.config.finalists)
            actor_nodes = guide._shortlist(env, guide.config.finalists)
            raw_records, actor_records = [], []
            for node in raw_nodes:
                raw_records.append(
                    evaluate_node(
                        case,
                        env,
                        guide,
                        node,
                        base_seed=args.seed + total_graphs,
                        geometry_seconds=args.geometry_seconds,
                        per_call_seconds=args.per_lp_seconds,
                        lp_limit=args.lp_trials,
                        include_official=False,
                    )
                )
            for node in actor_nodes:
                actor_records.append(
                    evaluate_node(
                        case,
                        env,
                        guide,
                        node,
                        base_seed=args.seed + total_graphs,
                        geometry_seconds=args.geometry_seconds,
                        per_call_seconds=args.per_lp_seconds,
                        lp_limit=args.lp_trials,
                        include_official=False,
                    )
                )
            raw_best = min(
                [baseline_cost] + [record["cost"] for record in raw_records if record["layout"] is not None]
            )
            actor_best = min(
                [baseline_cost] + [record["cost"] for record in actor_records if record["layout"] is not None]
            )
            reward = marginal_reward(raw_best, actor_best)
            path[-1].reward = reward
            batch.append((path, 0.))
            new_lp = initial["new_lp_calls"] + sum(
                record["new_lp_calls"] for record in raw_records + actor_records
            )
            total_lp += new_lp
            row = dict(
                group=case.group,
                blocks=case.blocks,
                perturb_steps=case.perturb_steps,
                baseline_cost=baseline_cost,
                raw_best=raw_best,
                actor_best=actor_best,
                reward=reward,
                raw_shortlist=len(raw_nodes),
                actor_shortlist=len(actor_nodes),
                ranking_transitions=len(path),
                new_lp_calls=new_lp,
                **graph,
            )
            rows.append(row)
            total_graphs += 1
            print(json.dumps(row, allow_nan=False), flush=True)
        evidence = trainer.update(batch, epochs=2, batch_size=128, gamma=1., gae_lambda=1.)
        row = dict(
            update=update,
            **evidence,
            graphs=rows,
            mean_reward=float(np.mean([record["reward"] for record in rows])),
            seconds=float(time.perf_counter() - started),
        )
        history.append(row)
        with (output / "training.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        metadata_update = dict(metadata, updates=update, graphs=total_graphs, new_lp_calls=total_lp)
        policy.save(output / f"graph_u{update:03d}.npz", metadata_update)
        print(
            json.dumps({key: value for key, value in row.items() if key != "graphs"}),
            flush=True,
        )
    final_metadata = dict(metadata, updates=args.updates, graphs=total_graphs, new_lp_calls=total_lp)
    policy.save(output / "final.npz", final_metadata)
    report = dict(
        metadata=final_metadata,
        checkpoint_sha256=sha256(output / "final.npz"),
        history=history,
    )
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"checkpoint": str(output / "final.npz"), "graphs": total_graphs}), flush=True)


if __name__ == "__main__":
    main()

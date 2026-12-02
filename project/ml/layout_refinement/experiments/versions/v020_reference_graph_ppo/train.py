"""Pretrain the latest graph-ranking PPO from reference-perturbed starts only."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import (
    PPOTrainer,
)
from project.ml.layout_refinement.experiments.versions.v018_graph_ppo.rollout import (
    graph_rollout,
)
from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
)
from project.scripts.experiment_store import sha256

from .cases import (
    DATA_ROOT,
    DEFAULT_PERTURB_STEPS,
    PROJECT,
    REFERENCE_ACTOR,
    REFERENCE_MODEL,
    ReferenceGraphCases,
)
from .runtime import (
    evaluate_node,
    load_reference_model,
    load_reference_policy,
    make_guide,
    prepare_case,
    with_annealing,
)


def _positive(value, name):
    if isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--actor", type=Path, default=REFERENCE_ACTOR)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--graphs-per-update", type=int, default=2)
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--perturb-steps", type=int, nargs="+", default=DEFAULT_PERTURB_STEPS)
    parser.add_argument("--fast-scores", type=int, default=512)
    parser.add_argument("--proposals", type=int, default=512)
    parser.add_argument("--lp-trials", type=int, default=16)
    parser.add_argument("--geometry-seconds", type=float, default=120.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--learning-rate", type=float, default=.0003)
    parser.add_argument("--entropy", type=float, default=.01)
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args(argv)

    for name in ("updates", "graphs_per_update", "per_scale", "fast_scores", "proposals", "lp_trials"):
        _positive(getattr(args, name), name)
    if args.updates < 3 or args.graphs_per_update < 2:
        parser.error("use at least 3 updates and 2 graphs per update")
    if args.geometry_seconds <= 0 or args.per_lp_seconds <= 0:
        parser.error("geometry time limits must be positive")
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    output.mkdir(parents=True)

    cases = ReferenceGraphCases(
        args.data,
        "training",
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=args.perturb_steps,
        sample_seed=args.seed,
    )
    policy, parent_sha256 = load_reference_policy(args.actor)
    reference_model = load_reference_model(args.reference_model)
    guide = make_guide(policy, reference_model, use_policy=True)
    with_annealing(guide, proposals=args.proposals, lp_trials=args.lp_trials)
    trainer = PPOTrainer(policy, args.seed, rate=args.learning_rate, entropy=args.entropy)
    rng = np.random.default_rng(args.seed)
    metadata = dict(
        policy.metadata,
        training_version="v020_reference_graph_ppo",
        initial_source="reference",
        groupflow_used=False,
        parent_sha256=parent_sha256,
        reference_model_sha256=sha256(args.reference_model),
        data_source=cases.source,
        graph_role_preserved=True,
        graph_training_semantics="Plackett_Luce_full_menu",
        reward_evaluator="v013_predicted_reference_gap_no_post_model",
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
    (output / "config.json").write_text(
        json.dumps(
            {
                **metadata,
                "updates": args.updates,
                "graphs_per_update": args.graphs_per_update,
                "per_scale": args.per_scale,
                "perturb_steps": list(args.perturb_steps),
                "geometry_seconds": args.geometry_seconds,
                "per_lp_seconds": args.per_lp_seconds,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    history = []
    total_graphs = 0
    total_lp = 0
    total_trials = 0
    cursor = 0
    for update in range(1, args.updates + 1):
        started = time.perf_counter()
        batch = []
        graph_rows = []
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
                raise RuntimeError("failed to materialize a reference start")
            prepared = prepare_case(
                case,
                guide,
                base_seed=args.seed + total_graphs,
                geometry_seconds=args.geometry_seconds,
                per_call_seconds=args.per_lp_seconds,
                lp_limit=args.lp_trials,
                include_official=False,
            )
            proposal_seed = int(rng.integers(2**31 - 1))
            path, graph = graph_rollout(
                prepared.env,
                guide,
                args.fast_scores,
                rng,
                stochastic=True,
                proposal_seed=proposal_seed,
            )
            if not path:
                raise RuntimeError(f"graph produced no ranking transitions for {case.group}")
            shortlist = guide._shortlist(prepared.env, guide.config.finalists)
            best = prepared.baseline_cost
            records = [prepared.initial_record]
            for node in shortlist:
                record = evaluate_node(
                    case,
                    prepared.env,
                    guide,
                    node,
                    base_seed=args.seed + total_graphs,
                    geometry_seconds=args.geometry_seconds,
                    per_call_seconds=args.per_lp_seconds,
                    lp_limit=args.lp_trials,
                    include_official=False,
                )
                records.append(record)
                if np.isfinite(record["cost"]):
                    best = min(best, float(record["cost"]))
            reward = float(100. * np.log(prepared.baseline_cost / best))
            path[-1].reward = reward
            batch.append((path, 0.))
            row = dict(
                group=case.group,
                blocks=case.blocks,
                perturb_steps=case.perturb_steps,
                perturbations=case.perturbations,
                baseline_cost=prepared.baseline_cost,
                best_cost=best,
                reward=reward,
                ranking_transitions=len(path),
                finalists=len(shortlist),
                new_lp_calls=sum(record["new_lp_calls"] for record in records),
                size_trials=sum(record["new_size_trials"] for record in records),
                proposal_seed=proposal_seed,
                **graph,
            )
            graph_rows.append(row)
            total_lp += row["new_lp_calls"]
            total_trials += row["size_trials"]
            total_graphs += 1
            print(json.dumps(row, allow_nan=False), flush=True)
        evidence = trainer.update(
            batch,
            epochs=2,
            batch_size=128,
            gamma=1.,
            gae_lambda=1.,
        )
        row = dict(
            update=update,
            **evidence,
            graphs=graph_rows,
            new_lp_calls=sum(graph["new_lp_calls"] for graph in graph_rows),
            mean_reward=float(np.mean([graph["reward"] for graph in graph_rows])),
            seconds=float(time.perf_counter() - started),
        )
        history.append(row)
        with (output / "training.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        save_metadata = dict(
            metadata,
            updates=update,
            graphs=total_graphs,
            new_lp_calls=total_lp,
            new_size_trials=total_trials,
        )
        policy.save(output / f"graph_u{update:03d}.npz", save_metadata)
        print(
            json.dumps(
                {
                    key: value
                    for key, value in row.items()
                    if key not in ("graphs",)
                }
            ),
            flush=True,
        )
    final_metadata = dict(
        metadata,
        updates=args.updates,
        graphs=total_graphs,
        new_lp_calls=total_lp,
        new_size_trials=total_trials,
    )
    policy.save(output / "final.npz", final_metadata)
    report = dict(
        metadata=final_metadata,
        checkpoint_sha256=sha256(output / "final.npz"),
        history=history,
    )
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"final_checkpoint": str(output / "final.npz"), "graphs": total_graphs}), flush=True)


if __name__ == "__main__":
    main()

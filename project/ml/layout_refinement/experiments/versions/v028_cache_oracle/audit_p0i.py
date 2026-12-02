"""P0I: measure whether raw top-6 misses useful candidates in the search cache."""

import argparse
from collections import Counter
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
from project.scripts.experiment_store import sha256

from .basket import cross_menu_shortlist, mixed_basket, unique_geometries


def _best(initial, nodes, records):
    values = [float(initial)]
    values.extend(
        float(records[repr(node.topology)]["official_cost"])
        for node in nodes
        if records[repr(node.topology)]["layout"] is not None
    )
    return min(values)


def run_case(case, policy, reference_model, args, *, proposal_seed):
    config = GuidedSearchConfig(use_policy=False, use_prediction=False, finalists=6)
    guide = CrossMenuGuide(policy, reference_model, actor_slots=1, config=config)
    guide.annealing = AnnealingConfig(proposals=args.proposals, lp_trials=4)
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
        baseline_layout = np.asarray(case.initial.layout, dtype=float)
        baseline_official = float(official_metrics(case, baseline_layout).cost)
    else:
        baseline_layout = np.asarray(initial["layout"], dtype=float)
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

    nodes = unique_geometries(env)
    raw_rank = {id(node): index for index, node in enumerate(nodes)}
    raw_nodes = nodes[: min(6, len(nodes))]
    actor_nodes = cross_menu_shortlist(nodes, policy, min(6, len(nodes)), actor_slots=1)
    basket = mixed_basket(
        nodes,
        policy,
        min(args.basket_size, len(nodes)),
        raw_guard=min(6, args.basket_size),
        actor_guard=min(6, args.basket_size),
        seed=args.seed + case.blocks * 1009 + proposal_seed,
    )
    records = {}
    candidate_rows = []
    for node, source in basket:
        key = repr(node.topology)
        record = evaluate_node(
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
        records[key] = record
        _, actor_score = policy._network("actor", node.actor_features[None, :])
        candidate_rows.append(
            dict(
                group=case.group,
                blocks=case.blocks,
                proposal_seed=proposal_seed,
                topology=key,
                raw_rank=raw_rank[id(node)],
                raw_cost=float(node.raw_cost),
                actor_score=float(actor_score[0]),
                features=[float(value) for value in node.actor_features],
                origin=getattr(node, "origin", "unknown"),
                depth=int(node.depth),
                basket_source=source,
                official_cost=record["official_cost"] if record["layout"] is not None else None,
                feasible=bool(record["layout"] is not None),
                lp_calls=int(record["new_lp_calls"]),
            )
        )
    valid = [
        node
        for node, _ in basket
        if records[repr(node.topology)]["layout"] is not None
    ]
    ranked = sorted(valid, key=lambda node: (records[repr(node.topology)]["official_cost"], node.raw_cost))
    raw_best = _best(baseline_official, raw_nodes, records)
    actor_best = _best(baseline_official, actor_nodes, records)
    basket_best = _best(baseline_official, valid, records)
    outside_nodes = [node for node in valid if node not in raw_nodes]
    outside_best = _best(baseline_official, outside_nodes, records)
    oracle = ranked[0] if ranked else None
    source = next((source for node, source in basket if node is oracle), None)
    oracle_raw_rank = nodes.index(oracle) if oracle is not None else None
    row = dict(
        group=case.group,
        blocks=case.blocks,
        proposal_seed=proposal_seed,
        initial=baseline_official,
        raw6=raw_best,
        actor6=actor_best,
        basket=args.basket_size,
        basket_oracle=basket_best,
        outside_raw6=outside_best,
        raw6_misses_oracle=basket_best < raw_best - 1e-9,
        outside_raw6_improves=basket_best < raw_best - 1e-9,
        actor6_matches_oracle=actor_best <= basket_best + 1e-9,
        actor6_beats_raw6=actor_best < raw_best - 1e-9,
        oracle_raw_rank=oracle_raw_rank,
        oracle_basket_source=source,
        evaluated=len(basket),
        valid=len(valid),
        lp_calls=sum(record["new_lp_calls"] for record in records.values()),
        graph=graph,
    )
    return row, candidate_rows


def aggregate(rows):
    methods = ("raw6", "actor6", "basket_oracle")
    result = {
        method: dict(
            weighted_official=score_total(
                [dict(blocks=row["blocks"], value=row[method]) for row in rows],
                "value",
            ),
            mean=float(np.mean([row[method] for row in rows])),
        )
        for method in methods
    }
    result["coverage"] = dict(
        raw6_misses_oracle=sum(row["raw6_misses_oracle"] for row in rows),
        outside_raw6_improves=sum(row["outside_raw6_improves"] for row in rows),
        actor6_matches_oracle=sum(row["actor6_matches_oracle"] for row in rows),
        actor6_beats_raw6=sum(row["actor6_beats_raw6"] for row in rows),
        oracle_source=dict(Counter(row["oracle_basket_source"] for row in rows)),
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--basket-size", type=int, default=32)
    parser.add_argument("--fast-scores", type=int, default=256)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--geometry-seconds", type=float, default=60.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument(
        "--proposal-seeds",
        type=int,
        nargs="+",
        default=[20261127, 20261128, 20261129],
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    if min(args.per_scale, args.basket_size, args.fast_scores, args.proposals) < 1:
        parser.error("basket and search counts must be positive")
    output.mkdir(parents=True)
    policy = Policy.load(args.checkpoint)
    if policy.metadata.get("groupflow_used") is not False:
        raise ValueError("P0I requires a reference-only checkpoint")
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
        phase="P0I",
        checkpoint_sha256=sha256(args.checkpoint),
        reference_model_sha256=sha256(args.reference_model),
        groupflow_used=False,
        arguments={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    )
    (output / "config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    rows, candidate_rows, skipped = [], [], {}
    started = time.perf_counter()
    for search_seed in args.proposal_seeds:
        for position in range(len(cases)):
            try:
                case = cases.case_at(position, np.random.default_rng(args.seed + position))
            except RejectedCase as exc:
                skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
                continue
            proposal_seed = int(search_seed) + int(case.blocks) * 1009
            row, details = run_case(
                case,
                policy,
                reference_model,
                args,
                proposal_seed=proposal_seed,
            )
            rows.append(row)
            candidate_rows.extend(details)
            print(json.dumps(row, allow_nan=False), flush=True)
    if not rows:
        raise RuntimeError("no P0I rows completed")
    summary = dict(
        config=config,
        cases=len(rows),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate(rows),
        rows=rows,
    )
    (output / "p0i.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with (output / "candidates.jsonl").open("w", encoding="utf-8") as stream:
        for row in candidate_rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    print(
        json.dumps(
            {"aggregate": summary["aggregate"], "elapsed_seconds": summary["elapsed_seconds"]},
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

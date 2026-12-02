"""P0K: equal-LP priority, random-topology and sizing-only baselines."""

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
    REFERENCE_ACTOR,
    REFERENCE_MODEL,
    ReferenceGraphCases,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    evaluate_node,
    load_reference_model,
    load_reference_policy,
    official_metrics,
    score_total,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy as StructuralPolicy,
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


def random_rollout(env, guide, fast_limit, rng, *, proposal_seed):
    """Randomize search control while retaining the same proposal generator."""
    frontier = {env.root.topology: env.root}
    proposals = np.random.default_rng(proposal_seed)
    expansions, menus = 0, []
    while (
        frontier
        and expansions < 256
        and env.counts["fast_scores"] < fast_limit
        and env.counts["topology_trials"] < 16384
    ):
        nodes_in_frontier = list(frontier.values())
        parent = nodes_in_frontier[int(rng.integers(len(nodes_in_frontier)))]
        frontier.pop(parent.topology)
        if parent.depth >= guide.config.max_depth:
            continue
        nodes, _ = env.candidates(
            parent,
            guide.config.candidate_pool,
            guide.config.guided_swaps,
            16384,
            fast_limit,
            proposals,
            lambda: False,
        )
        expansions += 1
        menus.append(len(nodes))
        count = min(guide.config.children_per_expansion, len(nodes))
        if count:
            indices = rng.permutation(len(nodes))[:count]
            for index in indices:
                node = nodes[int(index)]
                frontier[node.topology] = node
        if len(frontier) > guide.config.frontier_limit:
            entries = list(frontier.items())
            indices = rng.permutation(len(entries))[: guide.config.frontier_limit]
            frontier = {entries[int(index)][0]: entries[int(index)][1] for index in indices}
    return dict(
        fast_scores=env.counts["fast_scores"],
        expansions=expansions,
        menus=menus,
        max_depth=max(node.depth for node in env.cache.values()),
        unique_topologies=len(env.cache),
    )


def _prepare(case, guide):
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
        base_seed=guide.seed,
        geometry_seconds=guide.geometry_seconds,
        per_call_seconds=guide.per_call_seconds,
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


def _shortlist(env):
    return unique_geometries(env)[:6]


def _evaluate(case, env, guide, nodes):
    return [
        evaluate_node(
            case,
            env,
            guide,
            node,
            base_seed=guide.seed,
            geometry_seconds=guide.geometry_seconds,
            per_call_seconds=guide.per_call_seconds,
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


def priority_search(case, reference_model, args, *, proposal_seed, use_policy):
    config = GuidedSearchConfig(
        use_policy=use_policy,
        use_prediction=False,
        finalists=6,
    )
    guide = CrossMenuGuide(
        args._policy,
        reference_model,
        actor_slots=1 if use_policy else 0,
        config=config,
        annealing=AnnealingConfig(proposals=args.proposals, lp_trials=4),
    )
    guide.seed = args.seed
    guide.geometry_seconds = args.geometry_seconds
    guide.per_call_seconds = args.per_lp_seconds
    env, baseline, initial = _prepare(case, guide)
    _, graph = graph_rollout(
        env,
        guide,
        args.fast_scores,
        np.random.default_rng(args.seed),
        stochastic=False,
        proposal_seed=proposal_seed,
    )
    nodes = _shortlist(env)
    records = _evaluate(case, env, guide, nodes)
    return dict(
        cost=_best(baseline, records),
        initial=baseline,
        lp_calls=initial["new_lp_calls"] + sum(record["new_lp_calls"] for record in records),
        graph=dict(graph, shortlist=[repr(node.topology) for node in nodes]),
    )


def random_search(case, reference_model, args, *, proposal_seed, random_seed):
    config = GuidedSearchConfig(use_policy=False, use_prediction=False, finalists=6)
    guide = CrossMenuGuide(
        args._policy,
        reference_model,
        actor_slots=0,
        config=config,
        annealing=AnnealingConfig(proposals=args.proposals, lp_trials=4),
    )
    guide.seed = args.seed + random_seed
    guide.geometry_seconds = args.geometry_seconds
    guide.per_call_seconds = args.per_lp_seconds
    env, baseline, initial = _prepare(case, guide)
    graph = random_rollout(
        env,
        guide,
        args.fast_scores,
        np.random.default_rng(random_seed),
        proposal_seed=proposal_seed,
    )
    nodes = _shortlist(env)
    records = _evaluate(case, env, guide, nodes)
    return dict(
        cost=_best(baseline, records),
        initial=baseline,
        lp_calls=initial["new_lp_calls"] + sum(record["new_lp_calls"] for record in records),
        graph=dict(graph, shortlist=[repr(node.topology) for node in nodes]),
    )


def sizing_only(case, reference_model, args):
    config = GuidedSearchConfig(use_policy=False, use_prediction=False, finalists=1)
    guide = CrossMenuGuide(
        args._policy,
        reference_model,
        actor_slots=0,
        config=config,
        annealing=AnnealingConfig(
            proposals=args.proposals,
            lp_trials=args.target_lp,
        ),
    )
    guide.seed = args.seed
    guide.geometry_seconds = args.geometry_seconds
    guide.per_call_seconds = args.per_lp_seconds
    env = CrossMenuEnvironment(
        case.problem,
        case.initial.layout,
        guide.geometry_config.extend_factor,
        reference_model,
        max_depth=guide.config.max_depth,
        feature_period=guide.geometry_config.steps_per_episode,
    )
    baseline = float(official_metrics(case, case.initial.layout).cost)
    lp_calls, size_trials = 0, 0
    for attempt in range(args.target_lp):
        remaining = args.target_lp - lp_calls
        if remaining <= 0:
            break
        record = evaluate_node(
            case,
            env,
            guide,
            env.root,
            base_seed=args.seed + attempt * 7919,
            geometry_seconds=args.geometry_seconds,
            per_call_seconds=args.per_lp_seconds,
            lp_limit=remaining,
            include_official=True,
        )
        lp_calls += int(record["new_lp_calls"])
        size_trials += int(record["new_size_trials"])
        if record["layout"] is not None:
            baseline = min(baseline, float(record["official_cost"]))
        if record["new_lp_calls"] == 0:
            break
    return dict(
        cost=baseline,
        initial=baseline,
        lp_calls=lp_calls,
        size_trials=size_trials,
        feasible=lp_calls > 0,
    )


def aggregate(rows, methods):
    return {
        method: dict(
            weighted_official=score_total(
                [dict(blocks=row["blocks"], value=row[method]) for row in rows],
                "value",
            ),
            mean=float(np.mean([row[method] for row in rows])),
            wins_vs_priority_raw=sum(
                row[method] < row["priority_raw"] - 1e-9 for row in rows
            ),
            ties_vs_priority_raw=sum(
                abs(row[method] - row["priority_raw"]) <= 1e-9 for row in rows
            ),
            losses_vs_priority_raw=sum(
                row[method] > row["priority_raw"] + 1e-9 for row in rows
            ),
        )
        for method in methods
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--fast-scores", type=int, default=256)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--target-lp", type=int, default=28)
    parser.add_argument("--random-seeds", type=int, nargs="+", default=[101, 202, 303, 404, 505])
    parser.add_argument("--geometry-seconds", type=float, default=120.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    if min(args.per_scale, args.fast_scores, args.proposals, args.target_lp) < 1:
        parser.error("search and LP counts must be positive")
    if args.target_lp != 28:
        parser.error("the current comparison is defined at exactly 28 LP")
    output.mkdir(parents=True)
    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.seed,
    )
    reference_model = load_reference_model(args.reference_model)
    args._policy = StructuralPolicy.from_v2(load_reference_policy(REFERENCE_ACTOR)[0])
    config = dict(
        phase="P0K",
        groupflow_used=False,
        reference_model_sha256=sha256(args.reference_model),
        reference_actor_sha256=sha256(REFERENCE_ACTOR),
        target_lp=args.target_lp,
        arguments={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key != "_policy"
        },
    )
    (output / "config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    rows, skipped = [], {}
    started = time.perf_counter()
    for position in range(len(cases)):
        try:
            case = cases.case_at(position, np.random.default_rng(args.seed + position))
        except RejectedCase as exc:
            skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
            continue
        proposal_seed = int(args.seed + 10000 + case.blocks * 1009)
        priority_raw = priority_search(
            replace(case, cache={}),
            reference_model,
            args,
            proposal_seed=proposal_seed,
            use_policy=False,
        )
        priority_actor = priority_search(
            replace(case, cache={}),
            reference_model,
            args,
            proposal_seed=proposal_seed,
            use_policy=True,
        )
        random_results = [
            random_search(
                replace(case, cache={}),
                reference_model,
                args,
                proposal_seed=proposal_seed,
                random_seed=int(random_seed),
            )
            for random_seed in args.random_seeds
        ]
        sizing = sizing_only(replace(case, cache={}), reference_model, args)
        random_costs = [result["cost"] for result in random_results]
        row = dict(
            group=case.group,
            blocks=case.blocks,
            initial=priority_raw["initial"],
            priority_raw=priority_raw["cost"],
            priority_actor=priority_actor["cost"],
            random_topology=random_costs,
            random_topology_mean=float(np.mean(random_costs)),
            random_topology_best=float(np.min(random_costs)),
            sizing_only=sizing["cost"],
            lp_calls=dict(
                priority_raw=priority_raw["lp_calls"],
                priority_actor=priority_actor["lp_calls"],
                random_topology=[result["lp_calls"] for result in random_results],
                sizing_only=sizing["lp_calls"],
            ),
            graphs=dict(
                priority_raw=priority_raw["graph"],
                priority_actor=priority_actor["graph"],
                random_topology=[result["graph"] for result in random_results],
            ),
        )
        rows.append(row)
        print(
            json.dumps(
                {
                    key: value
                    for key, value in row.items()
                    if key != "graphs"
                },
                allow_nan=False,
            ),
            flush=True,
        )
    if not rows:
        raise RuntimeError("no P0K rows completed")
    expanded = []
    for row in rows:
        for index, cost in enumerate(row["random_topology"]):
            expanded.append(
                dict(
                    group=row["group"],
                    blocks=row["blocks"],
                    priority_raw=row["priority_raw"],
                    priority_actor=row["priority_actor"],
                    random_topology=cost,
                    sizing_only=row["sizing_only"],
                    random_seed=args.random_seeds[index],
                )
            )
    summary = dict(
        config=config,
        cases=len(rows),
        random_trials=len(expanded),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate(
            expanded,
            ("priority_raw", "priority_actor", "random_topology", "sizing_only"),
        ),
        case_random_mean=aggregate(
            [
                dict(
                    group=row["group"],
                    blocks=row["blocks"],
                    priority_raw=row["priority_raw"],
                    priority_actor=row["priority_actor"],
                    random_topology=row["random_topology_mean"],
                    sizing_only=row["sizing_only"],
                )
                for row in rows
            ],
            ("priority_raw", "priority_actor", "random_topology", "sizing_only"),
        ),
        lp_calls=dict(
            priority_raw=[row["lp_calls"]["priority_raw"] for row in rows],
            priority_actor=[row["lp_calls"]["priority_actor"] for row in rows],
            random_topology=[
                value for row in rows for value in row["lp_calls"]["random_topology"]
            ],
            sizing_only=[row["lp_calls"]["sizing_only"] for row in rows],
        ),
        rows=rows,
    )
    (output / "p0k.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "aggregate": summary["aggregate"],
                "case_random_mean": summary["case_random_mean"],
                "elapsed_seconds": summary["elapsed_seconds"],
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

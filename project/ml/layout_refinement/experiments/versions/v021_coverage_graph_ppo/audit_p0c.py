"""P0C: isolate raw coverage and stronger Actor control at fixed LP work."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import (
    Policy,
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
from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    evaluate_node,
    load_reference_model,
    make_guide,
    prepare_case,
    score_total,
    with_annealing,
)
from project.scripts.experiment_store import sha256

from .coverage import CoverageGuide, CoverageSearchConfig, coverage_nodes


def load_actor(path):
    policy = Policy.load(path)
    if policy.metadata.get("groupflow_used") is not False:
        raise ValueError("P0C actor must record groupflow_used=false")
    if policy.metadata.get("initial_source") != "reference":
        raise ValueError("P0C actor must be reference-conditioned")
    return policy


def _strong_guide(policy, reference_model, stock, *, use_policy):
    config = CoverageSearchConfig(use_policy=use_policy)
    return CoverageGuide(
        policy,
        reference_model,
        None,
        config,
        geometry_config=stock.geometry_config,
        annealing=stock.annealing,
    )


def _graph(env, guide, args, proposal_seed):
    _, record = graph_rollout(
        env,
        guide,
        args.fast_scores,
        np.random.default_rng(args.seed),
        stochastic=False,
        proposal_seed=proposal_seed,
    )
    return record


def _evaluate(case, prepared, guide, nodes, args, lp_limit):
    records = []
    for node in nodes:
        records.append(
            evaluate_node(
                case,
                prepared.env,
                guide,
                node,
                base_seed=args.seed,
                geometry_seconds=args.geometry_seconds,
                per_call_seconds=args.per_lp_seconds,
                lp_limit=lp_limit,
                include_official=True,
            )
        )
    return records


def _best_official(initial, records):
    return min(
        [float(initial)]
        + [float(record["official_cost"]) for record in records if record["layout"] is not None]
    )


def stock_mode(case, policy, reference_model, stock, args, *, use_policy, proposal_seed):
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
    graph = _graph(prepared.env, guide, args, proposal_seed)
    nodes = guide._shortlist(prepared.env, 6)
    records = _evaluate(prepared.case, prepared, guide, nodes, args, 4)
    return dict(
        initial=prepared.baseline_official,
        selected=_best_official(prepared.baseline_official, records),
        strategy_lp=sum(record["new_lp_calls"] for record in records),
        graph=graph,
        evaluated=len(records),
        records=records,
    )


def coverage_mode(case, policy, reference_model, stock, args, *, use_policy, proposal_seed):
    guide = _strong_guide(policy, reference_model, stock, use_policy=use_policy)
    with_annealing(guide, proposals=args.proposals, lp_trials=guide.config.finalist_lp)
    prepared = prepare_case(
        replace(case, cache={}),
        guide,
        base_seed=args.seed,
        geometry_seconds=args.geometry_seconds,
        per_call_seconds=args.per_lp_seconds,
        lp_limit=4,
        include_official=True,
    )
    graph = _graph(prepared.env, guide, args, proposal_seed)
    nodes = coverage_nodes(
        prepared.env,
        guide.config.coverage_window,
        actor_count=guide.config.actor_shortlist if use_policy else 0,
        seed=args.seed,
    )
    screened = _evaluate(
        prepared.case,
        prepared,
        guide,
        nodes,
        args,
        guide.config.screen_lp,
    )
    valid = [record for record in screened if record["layout"] is not None]
    finalist_records = sorted(valid, key=lambda record: record["cost"])[
        : guide.config.coverage_finalists
    ]
    nodes_by_topology = {repr(node.topology): node for node in nodes}
    finalist_nodes = [
        nodes_by_topology[record["topology"]]
        for record in finalist_records
    ]
    final = _evaluate(
        prepared.case,
        prepared,
        guide,
        finalist_nodes,
        args,
        guide.config.finalist_lp,
    )
    records = screened + final
    strategy_lp = sum(record["new_lp_calls"] for record in records)
    return dict(
        initial=prepared.baseline_official,
        selected=_best_official(prepared.baseline_official, final),
        strategy_lp=strategy_lp,
        graph=graph,
        screened=len(screened),
        evaluated=len(final),
        records=records,
    )


def aggregate(rows, keys):
    result = {}
    for key in keys:
        result[key] = dict(
            weighted_official=score_total(
                [dict(blocks=row["blocks"], value=row[key]) for row in rows],
                "value",
            ),
            mean=float(np.mean([row[key] for row in rows])),
            wins_vs_initial=sum(row[key] < row["initial"] - 1e-9 for row in rows),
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
    if min(args.fast_scores, args.proposals, args.per_scale) < 1:
        parser.error("search counts must be positive")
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
    policy = load_actor(args.checkpoint)
    stock = make_guide(policy, reference_model, use_policy=True)
    config = dict(
        phase="P0C",
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=sha256(args.checkpoint),
        reference_model_sha256=sha256(args.reference_model),
        baseline_actor_sha256=sha256(REFERENCE_ACTOR),
        data_source=cases.source,
        groupflow_used=False,
        official_runtime_factor=1.0,
        arguments={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        coverage=dict(
            window=16,
            screen_lp=1,
            finalists=4,
            finalist_lp=2,
            strategy_lp=24,
            policy_children=4,
            policy_expand_every=2,
            policy_frontier_count=32,
            actor_shortlist=2,
        ),
        source_sha256={
            path.name: sha256(path)
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
    )
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    started = time.perf_counter()
    rows = []
    failures = {}
    for seed in args.seeds:
        for position in range(len(cases)):
            try:
                case = cases.case_at(position, np.random.default_rng(args.seed + position))
            except RejectedCase as exc:
                failures[type(exc).__name__] = failures.get(type(exc).__name__, 0) + 1
                continue
            proposal_seed = int(seed) + int(case.blocks) * 1009
            methods = dict(
                stock_raw=stock_mode(
                    case,
                    policy,
                    reference_model,
                    stock,
                    args,
                    use_policy=False,
                    proposal_seed=proposal_seed,
                ),
                stock_actor=stock_mode(
                    case,
                    policy,
                    reference_model,
                    stock,
                    args,
                    use_policy=True,
                    proposal_seed=proposal_seed,
                ),
                coverage_raw=coverage_mode(
                    case,
                    policy,
                    reference_model,
                    stock,
                    args,
                    use_policy=False,
                    proposal_seed=proposal_seed,
                ),
                coverage_actor=coverage_mode(
                    case,
                    policy,
                    reference_model,
                    stock,
                    args,
                    use_policy=True,
                    proposal_seed=proposal_seed,
                ),
            )
            row = dict(
                group=case.group,
                blocks=case.blocks,
                seed=seed,
                initial=methods["stock_raw"]["initial"],
                stock_raw=methods["stock_raw"]["selected"],
                stock_actor=methods["stock_actor"]["selected"],
                coverage_raw=methods["coverage_raw"]["selected"],
                coverage_actor=methods["coverage_actor"]["selected"],
                graph_changed={
                    "stock_actor": methods["stock_raw"]["graph"]["cache_sha256"]
                    != methods["stock_actor"]["graph"]["cache_sha256"],
                    "coverage_raw": methods["stock_raw"]["graph"]["cache_sha256"]
                    != methods["coverage_raw"]["graph"]["cache_sha256"],
                    "coverage_actor": methods["stock_raw"]["graph"]["cache_sha256"]
                    != methods["coverage_actor"]["graph"]["cache_sha256"],
                },
                new_lp_calls={
                    key: value["strategy_lp"] for key, value in methods.items()
                },
                graph={
                    key: value["graph"] for key, value in methods.items()
                },
            )
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    if not rows:
        raise RuntimeError("no P0C rows completed")
    summary = dict(
        config=config,
        cases=len(rows),
        elapsed_seconds=time.perf_counter() - started,
        failures=failures,
        aggregate=aggregate(
            rows,
            ("stock_raw", "stock_actor", "coverage_raw", "coverage_actor"),
        ),
        graph_changed={
            key: sum(row["graph_changed"][key] for row in rows)
            for key in ("stock_actor", "coverage_raw", "coverage_actor")
        },
        rows=rows,
    )
    (output / "p0c.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"aggregate": summary["aggregate"], "elapsed_seconds": summary["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()

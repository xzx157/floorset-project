"""P0A candidate/action oracle and P0B post-pretraining graph audit.

All starts come from legal perturbations of training-split reference layouts.
GroupFlow is neither imported nor read.  Official R=1 costs are used only after
the solver-side calibrated search has produced a layout.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import (
    Policy,
)
from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
)
from project.ml.layout_refinement.experiments.versions.v018_graph_ppo.rollout import (
    graph_rollout,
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
    score_total,
    with_annealing,
)


def _unique_nodes(env):
    nodes, signatures = [], set()
    for node in sorted(
        (node for node in env.cache.values() if node is not env.root),
        key=lambda node: (node.raw_cost, node.depth),
    ):
        signature = np.round(node.raw, 8).tobytes()
        if signature not in signatures:
            nodes.append(node)
            signatures.add(signature)
    return nodes


def _select_oracle_pool(nodes, count, rng):
    if count < 1:
        raise ValueError("oracle candidate count must be positive")
    count = min(count, len(nodes))
    if count == 0:
        return []
    top_count = max(1, (count + 1) // 2)
    selected = list(nodes[:top_count])
    remaining = nodes[top_count:]
    if len(selected) < count and remaining:
        order = rng.permutation(len(remaining))
        selected.extend(remaining[int(index)] for index in order[: count - len(selected)])
    return selected


def _valid(record):
    return record["layout"] is not None and np.isfinite(record["cost"])


def _compact(record):
    return {
        key: value
        for key, value in record.items()
        if key not in ("layout", "topology")
    }


def _capture(initial, selected, oracle):
    denominator = float(initial) - float(oracle)
    if denominator <= 1e-12:
        return None
    return float(initial - selected) / denominator


def load_policy(path):
    if path is None:
        return load_reference_policy(REFERENCE_ACTOR)[0]
    policy = Policy.load(path)
    if policy.metadata.get("groupflow_used") is not False:
        raise ValueError("P0B checkpoint must explicitly record groupflow_used=false")
    return policy


def evaluate_records(case, prepared, guide, nodes, args, base_seed):
    records = []
    for node in nodes:
        records.append(
            evaluate_node(
                case,
                prepared.env,
                guide,
                node,
                base_seed=base_seed,
                geometry_seconds=args.geometry_seconds,
                per_call_seconds=args.per_lp_seconds,
                lp_limit=args.lp_trials,
                include_official=True,
            )
        )
    return records


def p0a_case(case, policy, reference_model, args, rng, base_seed):
    guide = make_guide(policy, reference_model, use_policy=False)
    with_annealing(guide, proposals=args.proposals, lp_trials=args.lp_trials)
    prepared = prepare_case(
        case,
        guide,
        base_seed=base_seed,
        geometry_seconds=args.geometry_seconds,
        per_call_seconds=args.per_lp_seconds,
        lp_limit=args.lp_trials,
        include_official=True,
    )
    _, graph = graph_rollout(
        prepared.env,
        guide,
        args.fast_scores,
        rng,
        stochastic=False,
        proposal_seed=int(rng.integers(2**31 - 1)),
    )
    nodes = _select_oracle_pool(
        _unique_nodes(prepared.env),
        min(args.oracle_candidates, len(prepared.env.cache) - 1),
        rng,
    )
    records = evaluate_records(case, prepared, guide, nodes, args, base_seed)
    valid = [record for record in records if _valid(record)]
    raw_order = sorted(valid, key=lambda record: record["raw_cost"])[: args.top_k]
    random_order = (
        [valid[int(index)] for index in rng.permutation(len(valid))[: args.top_k]]
        if valid
        else []
    )
    oracle_order = sorted(valid, key=lambda record: record["official_cost"])[: args.top_k]

    def best(records_in, key):
        return min(
            [prepared.baseline_official] + [record[key] for record in records_in],
            default=prepared.baseline_official,
        )

    action = {}
    for record in valid:
        bucket = action.setdefault(
            record["origin"],
            dict(count=0, better=0, worse=0, equal=0, mean_delta=0.0, new_lp=0),
        )
        delta = prepared.baseline_official - record["official_cost"]
        bucket["count"] += 1
        bucket["better"] += int(delta > 1e-9)
        bucket["worse"] += int(delta < -1e-9)
        bucket["equal"] += int(abs(delta) <= 1e-9)
        bucket["mean_delta"] += delta
        bucket["new_lp"] += record["new_lp_calls"]
    for bucket in action.values():
        bucket["mean_delta"] /= bucket["count"]
    raw_cost = best(raw_order, "official_cost")
    random_cost = best(random_order, "official_cost")
    oracle_cost = best(oracle_order, "official_cost")
    return dict(
        group=case.group,
        blocks=case.blocks,
        initial=round(prepared.baseline_official, 9),
        raw_top1=round(best(raw_order[:1], "official_cost"), 9),
        raw_topk=round(raw_cost, 9),
        random_topk=round(random_cost, 9),
        oracle_topk=round(oracle_cost, 9),
        capture_raw=_capture(prepared.baseline_official, raw_cost, oracle_cost),
        capture_random=_capture(prepared.baseline_official, random_cost, oracle_cost),
        candidates_evaluated=len(valid),
        graph=graph,
        action_benefit=action,
        new_lp_calls=prepared.initial_record["new_lp_calls"]
        + sum(record["new_lp_calls"] for record in records),
        new_size_trials=prepared.initial_record["new_size_trials"]
        + sum(record["new_size_trials"] for record in records),
        records=[_compact(record) for record in records],
    )


def _run_graph_mode(
    case,
    policy,
    reference_model,
    args,
    rng,
    base_seed,
    use_policy,
    proposal_seed,
):
    guide = make_guide(policy, reference_model, use_policy=use_policy)
    with_annealing(guide, proposals=args.proposals, lp_trials=args.lp_trials)
    prepared = prepare_case(
        replace(case, cache={}),
        guide,
        base_seed=base_seed,
        geometry_seconds=args.geometry_seconds,
        per_call_seconds=args.per_lp_seconds,
        lp_limit=args.lp_trials,
        include_official=True,
    )
    _, graph = graph_rollout(
        prepared.env,
        guide,
        args.fast_scores,
        rng,
        stochastic=False,
        proposal_seed=proposal_seed,
    )
    shortlist = guide._shortlist(prepared.env, args.top_k)
    records = evaluate_records(
        prepared.case,
        prepared,
        guide,
        shortlist,
        args,
        base_seed,
    )
    costs = [prepared.baseline_official] + [
        record["official_cost"] for record in records if _valid(record)
    ]
    return dict(
        initial=prepared.baseline_official,
        selected=min(costs),
        graph=graph,
        shortlist=[repr(node.topology) for node in shortlist],
        records=[_compact(record) for record in records],
        new_lp_calls=prepared.initial_record["new_lp_calls"]
        + sum(record["new_lp_calls"] for record in records),
        new_size_trials=prepared.initial_record["new_size_trials"]
        + sum(record["new_size_trials"] for record in records),
    )


def _run_random_mode(
    case,
    policy,
    reference_model,
    args,
    rng,
    base_seed,
    proposal_seed,
):
    guide = make_guide(policy, reference_model, use_policy=False)
    with_annealing(guide, proposals=args.proposals, lp_trials=args.lp_trials)
    prepared = prepare_case(
        replace(case, cache={}),
        guide,
        base_seed=base_seed,
        geometry_seconds=args.geometry_seconds,
        per_call_seconds=args.per_lp_seconds,
        lp_limit=args.lp_trials,
        include_official=True,
    )
    _, graph = graph_rollout(
        prepared.env,
        guide,
        args.fast_scores,
        rng,
        stochastic=False,
        proposal_seed=proposal_seed,
    )
    nodes = _unique_nodes(prepared.env)
    if nodes:
        order = rng.permutation(len(nodes))[: min(args.top_k, len(nodes))]
        nodes = [nodes[int(index)] for index in order]
    records = evaluate_records(
        prepared.case,
        prepared,
        guide,
        nodes,
        args,
        base_seed,
    )
    costs = [prepared.baseline_official] + [
        record["official_cost"] for record in records if _valid(record)
    ]
    return dict(
        initial=prepared.baseline_official,
        selected=min(costs),
        graph=graph,
        records=[_compact(record) for record in records],
        new_lp_calls=prepared.initial_record["new_lp_calls"]
        + sum(record["new_lp_calls"] for record in records),
        new_size_trials=prepared.initial_record["new_size_trials"]
        + sum(record["new_size_trials"] for record in records),
    )


def p0b_case(
    case,
    policy,
    reference_model,
    args,
    rng,
    base_seed,
    oracle,
    proposal_seed,
):
    raw = _run_graph_mode(
        case,
        policy,
        reference_model,
        args,
        rng,
        base_seed,
        False,
        proposal_seed,
    )
    actor = _run_graph_mode(
        case,
        policy,
        reference_model,
        args,
        rng,
        base_seed + 1,
        True,
        proposal_seed,
    )
    random = _run_random_mode(
        case,
        policy,
        reference_model,
        args,
        rng,
        base_seed + 2,
        proposal_seed,
    )
    evaluated_oracle = min(
        [raw["initial"], raw["selected"], actor["selected"], random["selected"]]
    )
    if oracle is not None:
        evaluated_oracle = min(evaluated_oracle, float(oracle))
    return dict(
        group=case.group,
        blocks=case.blocks,
        proposal_seed=proposal_seed,
        initial=round(raw["initial"], 9),
        raw=round(raw["selected"], 9),
        actor=round(actor["selected"], 9),
        random=round(random["selected"], 9),
        oracle=round(evaluated_oracle, 9),
        actor_capture=_capture(raw["initial"], actor["selected"], evaluated_oracle),
        raw_capture=_capture(raw["initial"], raw["selected"], evaluated_oracle),
        actor_vs_raw_percent=round(
            100.0 * (raw["selected"] / actor["selected"] - 1.0),
            6,
        ),
        graph_changed=raw["graph"]["cache_sha256"] != actor["graph"]["cache_sha256"],
        final_changed=abs(raw["selected"] - actor["selected"]) > 1e-9,
        new_lp_calls={
            "raw": raw["new_lp_calls"],
            "actor": actor["new_lp_calls"],
            "random": random["new_lp_calls"],
        },
        new_size_trials={
            "raw": raw["new_size_trials"],
            "actor": actor["new_size_trials"],
            "random": random["new_size_trials"],
        },
        raw_graph=raw["graph"],
        actor_graph=actor["graph"],
        raw_shortlist=raw["shortlist"],
        actor_shortlist=actor["shortlist"],
        records={"raw": raw["records"], "actor": actor["records"], "random": random["records"]},
    )


def aggregate(rows, keys):
    return {
        key: dict(
            weighted_official=score_total(
                [dict(blocks=row["blocks"], value=row[key]) for row in rows],
                "value",
            ),
            mean=float(np.mean([row[key] for row in rows])),
            wins_vs_initial=sum(row[key] < row["initial"] - 1e-9 for row in rows),
        )
        for key in keys
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("p0a", "p0b", "both"), default="both")
    parser.add_argument("--checkpoint", type=Path, help="pretrained ecbl_ppo/v2 checkpoint for P0B")
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--perturb-steps", type=int, nargs="+", default=DEFAULT_PERTURB_STEPS)
    parser.add_argument("--fast-scores", type=int, default=128)
    parser.add_argument("--oracle-candidates", type=int, default=12)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--proposals", type=int, default=512)
    parser.add_argument("--lp-trials", type=int, default=16)
    parser.add_argument("--geometry-seconds", type=float, default=120.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--p0b-seeds", type=int, nargs="+", default=[20261127, 20261128, 20261129])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.fast_scores < 1 or args.proposals < 1 or args.lp_trials < 1:
        parser.error("search and geometry counts must be positive")
    if args.per_scale < 1 or args.oracle_candidates < args.top_k or args.top_k < 1:
        parser.error("need positive per-scale and oracle candidates >= top-k")
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    if args.phase in ("p0b", "both") and args.checkpoint is None:
        parser.error("--checkpoint is required for P0B")
    output.mkdir(parents=True)

    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=args.perturb_steps,
        sample_seed=args.seed,
    )
    reference_model = load_reference_model(args.reference_model)
    baseline_policy = load_reference_policy(REFERENCE_ACTOR)[0]
    trained_policy = load_policy(args.checkpoint) if args.checkpoint else baseline_policy
    config = dict(
        phase=args.phase,
        data_source=cases.source,
        reference_model_sha256=sha256(args.reference_model),
        baseline_actor_sha256=sha256(REFERENCE_ACTOR),
        trained_actor_sha256=sha256(args.checkpoint) if args.checkpoint else None,
        groupflow_used=False,
        official_runtime_factor=1.0,
        arguments={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        source_sha256={
            path.name: sha256(path)
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
    )
    (output / "config.json").write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )
    rng = np.random.default_rng(args.seed)
    selected_cases = []
    for position in range(len(cases)):
        try:
            selected_cases.append(cases.case_at(position, rng))
        except RejectedCase:
            continue
    if not selected_cases:
        raise RuntimeError("failed to materialize P0 cases")
    p0a_rows = []
    oracle_by_group = {}
    started = time.perf_counter()
    if args.phase in ("p0a", "both"):
        for index, case in enumerate(selected_cases):
            row = p0a_case(
                replace(case, cache={}),
                baseline_policy,
                reference_model,
                args,
                rng,
                args.seed + index,
            )
            p0a_rows.append(row)
            oracle_by_group[row["group"]] = row["oracle_topk"]
            print(json.dumps({key: value for key, value in row.items() if key != "records"}), flush=True)
        p0a = dict(
            phase="P0A",
            rows=p0a_rows,
            aggregate=aggregate(p0a_rows, ("raw_top1", "raw_topk", "random_topk", "oracle_topk")),
        )
        (output / "p0a.json").write_text(
            json.dumps(p0a, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if args.phase in ("p0b", "both"):
        p0b_rows = []
        for proposal_seed in args.p0b_seeds:
            for index, case in enumerate(selected_cases):
                row = p0b_case(
                    replace(case, cache={}),
                    trained_policy,
                    reference_model,
                    args,
                    rng,
                    args.seed + 1000 + index,
                    oracle_by_group.get(case.group),
                    int(proposal_seed),
                )
                p0b_rows.append(row)
                print(
                    json.dumps(
                        {
                            key: value
                            for key, value in row.items()
                            if key not in ("records", "raw_shortlist", "actor_shortlist")
                        }
                    ),
                    flush=True,
                )
        p0b = dict(
            phase="P0B",
            checkpoint=str(args.checkpoint),
            rows=p0b_rows,
            aggregate=aggregate(
                p0b_rows,
                ("raw", "actor", "random", "oracle"),
            ),
            graph_changed=sum(row["graph_changed"] for row in p0b_rows),
            final_changed=sum(row["final_changed"] for row in p0b_rows),
        )
        (output / "p0b.json").write_text(
            json.dumps(p0b, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    summary = dict(
        config=config,
        cases=len(selected_cases),
        elapsed_seconds=time.perf_counter() - started,
        p0a=None if not p0a_rows else dict(
            aggregate=aggregate(p0a_rows, ("raw_top1", "raw_topk", "random_topk", "oracle_topk")),
        ),
        p0b=None if args.phase == "p0a" else json.loads((output / "p0b.json").read_text()),
    )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

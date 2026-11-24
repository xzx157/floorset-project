"""P0J: compare raw/direct-Actor finalists with a supervised raw-tail slot."""

import argparse
from pathlib import Path
import json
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
from project.ml.layout_refinement.experiments.versions.v028_cache_oracle.basket import (
    unique_geometries,
)
from project.scripts.experiment_store import sha256

from .guide import GatedTailGuide, TailAwareGuide, TailPortfolioGuide, TailValueGuide
from .tail_value import TailClassifier, TailValue


def _best(initial, nodes, records):
    values = [float(initial)]
    values.extend(
        float(records[repr(node.topology)]["official_cost"])
        for node in nodes
        if records[repr(node.topology)]["layout"] is not None
    )
    return min(values)


def run_case(case, direct_policy, tail_policy, value_model, classifier, reference_model, args, *, proposal_seed):
    config = GuidedSearchConfig(use_policy=False, use_prediction=False, finalists=6)
    guide = CrossMenuGuide(direct_policy, reference_model, actor_slots=1, config=config)
    guide.annealing = AnnealingConfig(proposals=args.proposals, lp_trials=4)
    tail_guide = TailAwareGuide(
        tail_policy,
        reference_model,
        actor_slots=1,
        tail_start=args.tail_start,
        tail_end=args.tail_end,
        config=config,
    )
    tail_guide.annealing = guide.annealing
    value_guide = TailValueGuide(
        direct_policy,
        reference_model,
        value_model,
        actor_slots=1,
        tail_start=args.tail_start,
        tail_end=args.tail_end,
        config=config,
    )
    value_guide.annealing = guide.annealing
    portfolio_guide = TailPortfolioGuide(
        direct_policy,
        reference_model,
        value_model,
        tail_start=args.tail_start,
        tail_end=args.tail_end,
        config=config,
    )
    portfolio_guide.annealing = guide.annealing
    gated_guide = GatedTailGuide(
        direct_policy,
        reference_model,
        classifier,
        tail_start=args.tail_start,
        tail_end=args.tail_end,
        config=config,
    )
    gated_guide.annealing = guide.annealing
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
    raw_nodes = nodes[: min(6, len(nodes))]
    direct_nodes = guide._shortlist(env, min(6, len(nodes)))
    tail_nodes = tail_guide._shortlist(env, min(6, len(nodes)))
    value_nodes = value_guide._shortlist(env, min(6, len(nodes)))
    portfolio_nodes = portfolio_guide._shortlist(env, min(6, len(nodes)))
    gated_nodes = gated_guide._shortlist(env, min(6, len(nodes)))
    union = {}
    for node in raw_nodes + direct_nodes + tail_nodes + value_nodes + portfolio_nodes + gated_nodes:
        union.setdefault(repr(node.topology), node)
    records = {
        key: evaluate_node(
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
        for key, node in union.items()
    }
    row = dict(
        group=case.group,
        blocks=case.blocks,
        proposal_seed=proposal_seed,
        initial=baseline_official,
        raw=_best(baseline_official, raw_nodes, records),
        direct_actor=_best(baseline_official, direct_nodes, records),
        tail_actor=_best(baseline_official, tail_nodes, records),
        tail_value=_best(baseline_official, value_nodes, records),
        portfolio=_best(baseline_official, portfolio_nodes, records),
        gated=_best(baseline_official, gated_nodes, records),
        tail_changed=bool({repr(node.topology) for node in tail_nodes} != {repr(node.topology) for node in direct_nodes}),
        value_changed=bool({repr(node.topology) for node in value_nodes} != {repr(node.topology) for node in direct_nodes}),
        portfolio_changed=bool({repr(node.topology) for node in portfolio_nodes} != {repr(node.topology) for node in direct_nodes}),
        gated_changed=bool({repr(node.topology) for node in gated_nodes} != {repr(node.topology) for node in direct_nodes}),
        evaluated=len(records),
        lp_calls=sum(record["new_lp_calls"] for record in records.values()),
        graph=graph,
    )
    return row


def aggregate(rows):
    methods = ("raw", "direct_actor", "tail_actor", "tail_value", "portfolio", "gated")
    return {
        method: dict(
            weighted_official=score_total(
                [dict(blocks=row["blocks"], value=row[method]) for row in rows],
                "value",
            ),
            mean=float(np.mean([row[method] for row in rows])),
            wins_vs_raw=sum(row[method] < row["raw"] - 1e-9 for row in rows),
            ties_vs_raw=sum(abs(row[method] - row["raw"]) <= 1e-9 for row in rows),
            losses_vs_raw=sum(row[method] > row["raw"] + 1e-9 for row in rows),
        )
        for method in methods
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct-checkpoint", type=Path, required=True)
    parser.add_argument("--tail-checkpoint", type=Path, required=True)
    parser.add_argument("--value-model", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--fast-scores", type=int, default=256)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--tail-start", type=int, default=6)
    parser.add_argument("--tail-end", type=int, default=128)
    parser.add_argument("--geometry-seconds", type=float, default=60.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--proposal-seeds", type=int, nargs="+", default=[20261127, 20261128, 20261129])
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    if min(args.per_scale, args.fast_scores, args.proposals) < 1:
        parser.error("search counts must be positive")
    if args.tail_start < 0 or args.tail_end <= args.tail_start:
        parser.error("tail window must be nonempty and start nonnegative")
    output.mkdir(parents=True)
    direct = Policy.load(args.direct_checkpoint)
    tail = Policy.load(args.tail_checkpoint)
    for policy in (direct, tail):
        if policy.metadata.get("groupflow_used") is not False:
            raise ValueError("P0J requires reference-only checkpoints")
    reference_model = load_reference_model(args.reference_model)
    value_model = TailValue.load(args.value_model)
    classifier = TailClassifier.load(args.classifier)
    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.seed,
    )
    config = dict(
        phase="P0J",
        direct_checkpoint_sha256=sha256(args.direct_checkpoint),
        tail_checkpoint_sha256=sha256(args.tail_checkpoint),
        value_model_sha256=sha256(args.value_model),
        classifier_sha256=sha256(args.classifier),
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
    rows, skipped = [], {}
    started = time.perf_counter()
    for search_seed in args.proposal_seeds:
        for position in range(len(cases)):
            try:
                case = cases.case_at(position, np.random.default_rng(args.seed + position))
            except RejectedCase as exc:
                skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
                continue
            proposal_seed = int(search_seed) + int(case.blocks) * 1009
            rows.append(
                run_case(
                    case,
                    direct,
                    tail,
                    value_model,
                    classifier,
                    reference_model,
                    args,
                    proposal_seed=proposal_seed,
                )
            )
            print(json.dumps(rows[-1], allow_nan=False), flush=True)
    if not rows:
        raise RuntimeError("no P0J rows completed")
    summary = dict(
        config=config,
        pairs=len(rows),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        aggregate=aggregate(rows),
        tail_changed=sum(row["tail_changed"] for row in rows),
        value_changed=sum(row["value_changed"] for row in rows),
        portfolio_changed=sum(row["portfolio_changed"] for row in rows),
        gated_changed=sum(row["gated_changed"] for row in rows),
        rows=rows,
    )
    (output / "p0j.json").write_text(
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

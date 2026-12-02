"""Collect real 4-LP sizing labels for finalist-selector training."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v002_fixed_rooms.checks import (
    check_layout,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import (
    ECBL,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import (
    SearchConfig,
)
from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
)
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import (
    AnnealingConfig,
    evaluate_sizes,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.objective import (
    CalibratedObjective,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    DATA_ROOT,
    DEFAULT_PERTURB_STEPS,
    PROJECT,
    REFERENCE_MODEL,
    ReferenceGraphCases,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    load_reference_model,
    topology_seed,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.environment import (
    RelationalEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.portfolio import (
    _stock_search as stock_beam_search,
)
from project.ml.layout_refinement.experiments.versions.v041_semantic_ga_ppo.genome import (
    mutate_topology,
)
from project.scripts.experiment_store import sha256


def _topology_record(topology):
    return dict(
        order=[int(value) for value in topology.order],
        direction=[int(value) for value in topology.direction],
        cover=[int(value) for value in topology.cover],
        block_count=int(topology.block_count),
    )


def _size_node(env, node, cache, *, geometry, annealing, per_lp_seconds, seed):
    key = repr(node.topology)
    if key in cache:
        return cache[key]
    started = time.perf_counter()
    outcome = evaluate_sizes(
        env,
        env.state(node),
        geometry,
        annealing,
        4,
        started + 4. * per_lp_seconds,
        per_lp_seconds,
        topology_seed(seed, node.topology),
    )
    valid = (
        outcome.layout is not None
        and check_layout(env.problem, outcome.layout).is_feasible
    )
    result = dict(
        valid=bool(valid),
        cost=float(env.objective.measure(outcome.layout)[0]) if valid else None,
        lp_calls=int(outcome.lp_calls),
        size_trials=int(outcome.trials),
    )
    cache[key] = result
    return result


def _ga_children(case, reference_model, *, seed, seed_fast_scores, children):
    env, _ = stock_beam_search(
        case.problem,
        case.initial,
        reference_model,
        None,
        None,
        SimpleNamespace(
            candidate_pool=64,
            guided_swaps=32,
            stock_expansions=128,
            children=8,
            frontier_limit=128,
            feature_period=8,
        ),
        seed_fast_scores,
        seed,
    )
    ordered = sorted(
        (node for node in env.cache.values() if node is not env.root),
        key=lambda node: node.raw_cost,
    )
    selected = ordered[:1]
    rng = np.random.default_rng(seed + 17)
    sizes = case.initial.layout[:, 2:]
    reference_xy = case.initial.layout[:, :2]
    objective = CalibratedObjective(case.problem, reference_model)
    attempts = 0
    while len(selected) < children and attempts < max(children * 100, 1):
        attempts += 1
        base = ordered[int(rng.integers(len(ordered)))] if ordered else env.root
        mutated = mutate_topology(
            case.problem,
            objective,
            base.topology,
            sizes,
            reference_xy,
            rng,
            steps=2,
            greedy_probability=.35,
        )
        if mutated is None:
            continue
        topology, cost = mutated
        selected.append(
            SimpleNamespace(
                topology=topology,
                raw_cost=float(cost),
            )
        )
    return selected[:children]


def _row(case, topology, raw_cost, sized_cost, root_sized_cost, source, step):
    return dict(
        group=case.group,
        blocks=int(case.blocks),
        split=case.split,
        topology=_topology_record(topology),
        raw_cost=float(raw_cost),
        sized_cost=float(sized_cost),
        root_sized_cost=float(root_sized_cost),
        source=str(source),
        step=int(step),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--split", choices=("training", "validation"), default="training")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--children", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--candidate-pool", type=int, default=12)
    parser.add_argument("--label-candidates", type=int, default=3)
    parser.add_argument("--seed-fast-scores", type=int, default=64)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--lp-trials", type=int, default=4)
    parser.add_argument("--per-lp-seconds", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=20261310)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(
        args.per_scale,
        args.children,
        args.steps,
        args.candidate_pool,
        args.label_candidates,
        args.seed_fast_scores,
        args.proposals,
        args.lp_trials,
    ) < 1:
        parser.error("collection counts must be positive")
    if args.per_lp_seconds <= 0:
        parser.error("per-lp-seconds must be positive")
    output = args.output.resolve()
    if not output.is_relative_to(PROJECT) or output.exists():
        parser.error("choose a new output inside project/")
    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.seed,
    )
    reference = load_reference_model(args.reference_model)
    geometry = SearchConfig()
    annealing = AnnealingConfig(
        proposals=args.proposals,
        lp_trials=args.lp_trials,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], {}
    for case_index in range(len(cases)):
        try:
            case = cases.case_at(
                case_index,
                np.random.default_rng(args.seed + case_index),
            )
        except RejectedCase as exc:
            skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
            continue
        objective = CalibratedObjective(case.problem, reference)
        cache = {}
        root_topology = (
            case.initial.topology
            if case.initial.topology is not None
            else ECBL.from_layout(case.initial.layout, extend_factor=2.)
        )
        root_env = RelationalEnvironment(
            case.problem,
            case.initial.layout,
            2.,
            reference,
            None,
            root_topology,
            objective=objective,
            global_limit=12,
            global_every=3,
            random_global=4,
            feature_period=8,
        )
        root_size = _size_node(
            root_env,
            root_env.root,
            cache,
            geometry=geometry,
            annealing=annealing,
            per_lp_seconds=args.per_lp_seconds,
            seed=args.seed + case_index * 1009,
        )
        if not root_size["valid"]:
            skipped["invalid_root_sizing"] = skipped.get("invalid_root_sizing", 0) + 1
            continue
        root_sized_cost = float(root_size["cost"])
        children = _ga_children(
            case,
            reference,
            seed=args.seed + case_index * 1009,
            seed_fast_scores=args.seed_fast_scores,
            children=args.children,
        )
        for child_index, child in enumerate(children):
            env = RelationalEnvironment(
                case.problem,
                case.initial.layout,
                2.,
                reference,
                None,
                child.topology,
                objective=objective,
                global_limit=12,
                global_every=3,
                random_global=4,
                feature_period=8,
            )
            current = env.root
            current_size = _size_node(
                env,
                current,
                cache,
                geometry=geometry,
                annealing=annealing,
                per_lp_seconds=args.per_lp_seconds,
                seed=args.seed + case_index * 1009 + child_index * 7919,
            )
            if not current_size["valid"]:
                continue
            rows.append(
                _row(
                    case,
                    current.topology,
                    current.raw_cost,
                    current_size["cost"],
                    root_sized_cost,
                    f"child:{child_index}",
                    0,
                )
            )
            rng = np.random.default_rng(
                args.seed + case_index * 1009 + child_index * 7919
            )
            for step in range(args.steps):
                candidates, _ = env.candidates(
                    current,
                    args.candidate_pool,
                    12,
                    16384,
                    4096,
                    rng,
                    lambda: False,
                )
                if not candidates:
                    break
                order = np.argsort(
                    [node.raw_cost for node in candidates],
                    kind="stable",
                )[: min(args.label_candidates, len(candidates))]
                for index in order:
                    node = candidates[int(index)]
                    result = _size_node(
                        env,
                        node,
                        cache,
                        geometry=geometry,
                        annealing=annealing,
                        per_lp_seconds=args.per_lp_seconds,
                        seed=args.seed + case_index * 1009 + child_index * 7919 + step * 101,
                    )
                    if result["valid"]:
                        rows.append(
                            _row(
                                case,
                                node.topology,
                                node.raw_cost,
                                result["cost"],
                                root_sized_cost,
                                f"local:{child_index}",
                                step + 1,
                            )
                        )
                current = candidates[int(np.argmin([node.raw_cost for node in candidates]))]
        print(
            json.dumps(
                {
                    "group": case.group,
                    "blocks": case.blocks,
                    "labels": len(rows),
                }
            ),
            flush=True,
        )
    if not rows:
        raise RuntimeError("no sizing labels collected")
    output.write_text(
        "\n".join(json.dumps(row, allow_nan=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    report = dict(
        split=args.split,
        cases=len(cases),
        labels=len(rows),
        skipped=skipped,
        output=str(output),
        source=dict(
            data=str(args.data),
            reference_model_sha256=sha256(args.reference_model),
        ),
        arguments={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    )
    report_path = output.with_suffix(".json")
    if report_path.exists():
        raise ValueError("refusing to overwrite collection report")
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

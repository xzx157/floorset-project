"""Collect real post-sizing candidate Q labels from internal search states."""

import argparse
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
    REFERENCE_ACTOR,
    REFERENCE_MODEL,
    ReferenceGraphCases,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    load_reference_model,
    load_reference_policy,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    topology_seed,
)
from project.scripts.experiment_store import sha256

from .environment import RelationalEnvironment
from .features import lookahead_features


def _evaluate(
    env,
    node,
    cache,
    *,
    geometry,
    annealing,
    per_lp_seconds,
    seed,
):
    key = repr(node.topology)
    if key in cache:
        row = dict(cache[key])
        row["cached"] = True
        return row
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
    valid = outcome.layout is not None
    cost = env.objective.measure(outcome.layout)[0] if valid else float("inf")
    row = dict(
        topology=key,
        valid=bool(valid),
        cost=float(cost),
        lp_calls=int(outcome.lp_calls),
        size_trials=int(outcome.trials),
        seconds=float(time.perf_counter() - started),
        cached=False,
    )
    cache[key] = row
    return row


def _episode(
    case,
    reference_model,
    policy,
    geometry,
    annealing,
    *,
    seed,
    steps,
    candidate_pool,
    labels,
    per_lp_seconds,
    cache,
):
    env = RelationalEnvironment(
        case.problem,
        case.initial.layout,
        2.0,
        reference_model,
        None,
        case.initial.topology,
        objective=CalibratedObjective(case.problem, reference_model),
        global_limit=min(24, candidate_pool),
        global_every=3,
        random_global=8,
        feature_period=8,
    )
    root = _evaluate(
        env,
        env.root,
        cache,
        geometry=geometry,
        annealing=annealing,
        per_lp_seconds=per_lp_seconds,
        seed=seed,
    )
    if not root["valid"]:
        return [], dict(root_valid=False, transitions=0)
    root_cost = root["cost"]
    frontier = {env.root.topology: env.root}
    proposals = np.random.default_rng(seed + 7919)
    rng = np.random.default_rng(seed)
    rows = []
    for step in range(steps):
        if not frontier:
            break
        parent = min(frontier.values(), key=lambda node: (node.raw_cost, node.depth))
        frontier.pop(parent.topology)
        candidates, _ = env.candidates(
            parent,
            candidate_pool,
            17,
            16384,
            4096,
            proposals,
            lambda: False,
        )
        if not candidates:
            continue
        features = lookahead_features(
            parent,
            candidates,
            policy,
            initial_raw=float(env.root.raw_cost),
            best_raw_so_far=min(float(node.raw_cost) for node in env.cache.values()),
            step=step,
            steps=steps,
            max_depth=128,
        )
        raw_order = np.argsort(
            np.asarray([node.raw_cost for node in candidates]),
            kind="stable",
        )
        labeled = [int(raw_order[0]), int(raw_order[1])]
        for index in rng.permutation(len(candidates)):
            if len(labeled) >= labels:
                break
            if int(index) not in labeled:
                labeled.append(int(index))
        labeled = labeled[:labels]
        actual = [
            _evaluate(
                env,
                candidates[index],
                cache,
                geometry=geometry,
                annealing=annealing,
                per_lp_seconds=per_lp_seconds,
                seed=seed,
            )
            for index in labeled
        ]
        valid_indices = [index for index, row in enumerate(actual) if row["valid"]]
        if len(valid_indices) < 2:
            continue
        labeled = [labeled[index] for index in valid_indices]
        actual = [actual[index] for index in valid_indices]
        targets = np.asarray(
            [
                100. * np.log(max(root_cost, 1e-12) / row["cost"])
                for row in actual
            ],
            dtype=float,
        )
        chosen = int(np.argmax(targets))
        selected = candidates[labeled[chosen]]
        rows.append(
            dict(
                features=features[labeled].tolist(),
                chosen=chosen,
                target=float(targets[chosen]),
                menu_rewards=targets.tolist(),
                menu_targets=targets.tolist(),
                root_cost=float(root_cost),
                selected_cost=float(actual[chosen]["cost"]),
                selected_raw=float(selected.raw_cost),
                step=int(step),
            )
        )
        for node in sorted(candidates, key=lambda node: node.raw_cost)[:4]:
            frontier[node.topology] = node
        if len(frontier) > 32:
            frontier = {
                node.topology: node
                for node in sorted(frontier.values(), key=lambda node: node.raw_cost)[:32]
            }
    metadata = dict(
        group=case.group,
        blocks=int(case.blocks),
        seed=int(seed),
        transitions=len(rows),
        root_cost=float(root_cost),
        root_lp=int(root["lp_calls"]),
        cache_entries=len(cache),
        fast_scores=int(env.counts["fast_scores"]),
        expansions=int(len(rows)),
    )
    return rows, metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--actor", type=Path, default=REFERENCE_ACTOR)
    parser.add_argument("--split", choices=("training", "validation"), default="training")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--candidate-pool", type=int, default=24)
    parser.add_argument("--labels", type=int, default=4)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--lp-trials", type=int, default=4)
    parser.add_argument("--per-lp-seconds", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=20261260)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(
        args.per_scale,
        args.episodes,
        args.steps,
        args.candidate_pool,
        args.labels,
        args.proposals,
        args.lp_trials,
    ) < 1:
        parser.error("sample and search counts must be positive")
    if args.per_lp_seconds <= 0:
        parser.error("per-LP time must be positive")
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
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
    policy, _ = load_reference_policy(args.actor)
    geometry = SearchConfig(**policy.metadata["search_config"])
    annealing = AnnealingConfig(
        proposals=args.proposals,
        lp_trials=args.lp_trials,
    )
    rows, episodes, skipped = [], [], {}
    started = time.perf_counter()
    for position in range(len(cases)):
        try:
            case = cases.case_at(position, np.random.default_rng(args.seed + position))
        except RejectedCase as exc:
            skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
            continue
        cache = {}
        for episode in range(args.episodes):
            episode_seed = int(args.seed + position * 100003 + episode * 1009)
            episode_rows, metadata = _episode(
                case,
                reference_model,
                policy,
                geometry,
                annealing,
                seed=episode_seed,
                steps=args.steps,
                candidate_pool=args.candidate_pool,
                labels=args.labels,
                per_lp_seconds=args.per_lp_seconds,
                cache=cache,
            )
            rows.extend(episode_rows)
            episodes.append(metadata)
            print(json.dumps(metadata, allow_nan=False), flush=True)
    if not rows:
        raise RuntimeError("no post-sizing candidate labels collected")
    data_path = output / "transitions.jsonl"
    with data_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    report = dict(
        split=args.split,
        blocks=list(args.blocks),
        per_scale=args.per_scale,
        episodes_requested=args.episodes,
        steps=args.steps,
        candidate_pool=args.candidate_pool,
        labels=args.labels,
        proposals=args.proposals,
        lp_trials=args.lp_trials,
        per_lp_seconds=args.per_lp_seconds,
        completed_episodes=len(episodes),
        transitions=len(rows),
        skipped=skipped,
        elapsed_seconds=time.perf_counter() - started,
        source=dict(
            data=cases.source,
            reference_model_sha256=sha256(args.reference_model),
            actor_sha256=sha256(args.actor),
        ),
        transition_sha256=sha256(data_path),
        episodes=episodes,
    )
    (output / "metadata.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "transitions": len(rows),
                "episodes": len(episodes),
                "elapsed_seconds": report["elapsed_seconds"],
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

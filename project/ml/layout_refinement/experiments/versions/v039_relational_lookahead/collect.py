"""Collect cheap Monte-Carlo ECBL trajectories for lookahead Q learning."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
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
from project.scripts.experiment_store import sha256

from .environment import RelationalEnvironment
from .features import lookahead_features


def _future_raw(
    case,
    candidate,
    reference_model,
    *,
    seed,
    depth,
    pool,
    frontier_width,
):
    environment = RelationalEnvironment(
        case.problem,
        case.initial.layout,
        extend_factor=2.0,
        reference_model=reference_model,
        post_model=None,
        topology=candidate.topology,
        objective=CalibratedObjective(case.problem, reference_model),
        global_limit=min(8, pool),
        global_every=3,
        random_global=3,
        feature_period=8,
    )
    if abs(float(environment.root.raw_cost) - float(candidate.raw_cost)) > 1e-8:
        raise RuntimeError("future rollout changed the candidate raw score")
    frontier = {environment.root.topology: environment.root}
    rng = np.random.default_rng(seed)
    best = float(environment.root.raw_cost)
    for _ in range(depth):
        if not frontier:
            break
        parent = min(frontier.values(), key=lambda node: (node.raw_cost, node.depth))
        frontier.pop(parent.topology)
        nodes, _ = environment.candidates(
            parent,
            pool,
            8,
            16384,
            4096,
            rng,
            lambda: False,
        )
        if not nodes:
            continue
        best = min(best, *(float(node.raw_cost) for node in nodes))
        for node in sorted(nodes, key=lambda node: node.raw_cost)[:frontier_width]:
            frontier[node.topology] = node
    return best


def _episode(
    case,
    reference_model,
    policy,
    *,
    seed,
    steps,
    candidate_pool,
    epsilon,
    frontier_limit,
    lookahead_candidates,
    lookahead_depth,
    lookahead_pool,
    lookahead_frontier,
):
    environment = RelationalEnvironment(
        case.problem,
        case.initial.layout,
        extend_factor=2.0,
        reference_model=reference_model,
        post_model=None,
        topology=case.initial.topology,
        objective=CalibratedObjective(case.problem, reference_model),
        global_limit=min(24, candidate_pool),
        global_every=3,
        random_global=8,
        feature_period=8,
    )
    frontier = {environment.root.topology: environment.root}
    proposals = np.random.default_rng(seed + 7919)
    rng = np.random.default_rng(seed)
    initial_raw = float(environment.root.raw_cost)
    best_raw = initial_raw
    path = [environment.root]
    transitions = []
    for step in range(steps):
        if not frontier:
            break
        candidates_in_frontier = list(frontier.values())
        if rng.random() < .30:
            parent = candidates_in_frontier[int(rng.integers(len(candidates_in_frontier)))]
        else:
            parent = min(candidates_in_frontier, key=lambda node: (node.raw_cost, node.depth))
        frontier.pop(parent.topology)
        if parent.depth >= 128:
            continue
        candidates, _ = environment.candidates(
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
            initial_raw=initial_raw,
            best_raw_so_far=best_raw,
            step=step,
            steps=steps,
            max_depth=128,
        )
        actor_scores = features[:, len(features[0]) - 13]
        raw_order = np.argsort(
            np.asarray([node.raw_cost for node in candidates]),
            kind="stable",
        )
        labeled = [int(raw_order[0]), int(raw_order[1]), int(raw_order[-1])]
        actor_best = int(np.argmax(actor_scores))
        if actor_best not in labeled:
            labeled.append(actor_best)
        for index in rng.permutation(len(candidates)):
            if len(labeled) >= lookahead_candidates:
                break
            if int(index) not in labeled:
                labeled.append(int(index))
        labeled = labeled[:lookahead_candidates]
        menu_rewards = 100. * np.log(
            max(float(parent.raw_cost), 1e-12)
            / np.maximum(
                np.asarray([candidates[index].raw_cost for index in labeled]),
                1e-12,
            )
        )
        menu_targets = []
        for index in labeled:
            future = _future_raw(
                case,
                candidates[index],
                reference_model,
                seed=seed + 104729 * (step + 1) + index,
                depth=lookahead_depth,
                pool=lookahead_pool,
                frontier_width=lookahead_frontier,
            )
            menu_targets.append(
                100. * np.log(
                    max(float(parent.raw_cost), 1e-12)
                    / max(float(future), 1e-12)
                )
            )
        menu_targets = np.asarray(menu_targets, dtype=float)
        if rng.random() < epsilon:
            chosen = int(rng.integers(len(labeled)))
        else:
            chosen = int(np.argmax(menu_targets))
        selected = candidates[labeled[chosen]]
        transitions.append(
            dict(
                features=features[labeled],
                chosen=chosen,
                target=float(menu_targets[chosen]),
                menu_rewards=menu_rewards,
                menu_targets=menu_targets,
                parent_raw=float(parent.raw_cost),
                selected_raw=float(selected.raw_cost),
                future_raw=float(
                    parent.raw_cost / np.exp(menu_targets[chosen] / 100.)
                ),
                step=step,
            )
        )
        path.append(selected)
        best_raw = min(best_raw, float(selected.raw_cost))
        children = sorted(candidates, key=lambda node: (node.raw_cost, node.depth))[
            : min(4, len(candidates))
        ]
        if selected not in children:
            children.append(selected)
        for node in children:
            frontier[node.topology] = node
        if len(frontier) > frontier_limit:
            ordered = sorted(frontier.values(), key=lambda node: node.raw_cost)
            frontier = {node.topology: node for node in ordered[:frontier_limit]}
    rows = []
    for transition in transitions:
        rows.append(
            dict(
                features=np.asarray(transition["features"], dtype=float).tolist(),
                chosen=int(transition["chosen"]),
                target=float(transition["target"]),
                menu_rewards=np.asarray(transition["menu_rewards"], dtype=float).tolist(),
                menu_targets=np.asarray(transition["menu_targets"], dtype=float).tolist(),
                parent_raw=float(transition["parent_raw"]),
                selected_raw=float(transition["selected_raw"]),
                future_raw=float(transition["future_raw"]),
                step=int(transition["step"]),
            )
        )
    metadata = dict(
        group=case.group,
        blocks=int(case.blocks),
        perturb_steps=int(case.perturb_steps),
        seed=int(seed),
        initial_raw=initial_raw,
        best_raw=float(best_raw),
        transitions=len(rows),
        fast_scores=int(environment.counts["fast_scores"]),
        expansions=int(len(path) - 1),
        global_swap=int(environment.counts["global_swap"]),
        global_relocate=int(environment.counts["global_relocate"]),
    )
    return rows, metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--actor", type=Path, default=REFERENCE_ACTOR)
    parser.add_argument("--split", choices=("training", "validation"), default="training")
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--candidate-pool", type=int, default=32)
    parser.add_argument("--frontier-limit", type=int, default=32)
    parser.add_argument("--lookahead-candidates", type=int, default=6)
    parser.add_argument("--lookahead-depth", type=int, default=2)
    parser.add_argument("--lookahead-pool", type=int, default=12)
    parser.add_argument("--lookahead-frontier", type=int, default=4)
    parser.add_argument("--epsilon", type=float, default=.25)
    parser.add_argument("--seed", type=int, default=20261250)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(
        args.per_scale,
        args.episodes,
        args.steps,
        args.candidate_pool,
        args.frontier_limit,
        args.lookahead_candidates,
        args.lookahead_depth,
        args.lookahead_pool,
        args.lookahead_frontier,
    ) < 1:
        parser.error("sample and search counts must be positive")
    if not 0 <= args.epsilon <= 1:
        parser.error("epsilon must be in [0, 1]")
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
    policy, _actor_sha256 = load_reference_policy(args.actor)
    rows, episodes, skipped = [], [], {}
    started = time.perf_counter()
    for position in range(len(cases)):
        try:
            case = cases.case_at(position, np.random.default_rng(args.seed + position))
        except RejectedCase as exc:
            skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
            continue
        for episode in range(args.episodes):
            episode_seed = int(args.seed + position * 100003 + episode * 1009)
            episode_rows, metadata = _episode(
                case,
                reference_model,
                policy,
                seed=episode_seed,
                steps=args.steps,
                candidate_pool=args.candidate_pool,
                epsilon=args.epsilon,
                frontier_limit=args.frontier_limit,
                lookahead_candidates=args.lookahead_candidates,
                lookahead_depth=args.lookahead_depth,
                lookahead_pool=args.lookahead_pool,
                lookahead_frontier=args.lookahead_frontier,
            )
            rows.extend(episode_rows)
            episodes.append(metadata)
            print(json.dumps(metadata, allow_nan=False), flush=True)
    if not rows:
        raise RuntimeError("no training transitions were collected")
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
        lookahead_candidates=args.lookahead_candidates,
        lookahead_depth=args.lookahead_depth,
        lookahead_pool=args.lookahead_pool,
        lookahead_frontier=args.lookahead_frontier,
        epsilon=args.epsilon,
        cases=len(cases),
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

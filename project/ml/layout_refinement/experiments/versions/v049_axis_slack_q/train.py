"""Fit axis decisions on counterfactual transitions from v020 training starts."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from project.ml.layout_refinement.geometry import check_layout
from project.scripts.experiment_store import save_json, sha256

from ..v020_reference_graph_ppo.runtime import load_reference_model
from ..v048_operator_q.moves import warmup
from .cases import DATA_ROOT, PROJECT, REFERENCE_MODEL, SCALES, V020Cases
from .policy import AxisPolicy
from .search import ACTIONS, AxisConfig, AxisSearch, deterministic_action, primitives


def log_cost(state, labels, maximum):
    wire, area, soft = primitives(state)
    reference_wire = float(labels[-2] + labels[-1])
    reference_area = float(labels[0])
    wire_gap = max(0., (wire - reference_wire) / max(1e-6, reference_wire))
    area_gap = max(0., (area - reference_area) / max(1e-6, reference_area))
    return min(np.log(9.999999), np.log1p(.5 * (wire_gap + area_gap)) + 2. * soft / maximum)


def collect(cases, reference, config, seed):
    if cases.source["split"] != "training":
        raise ValueError("axis value updates require audited training cases")
    rng = np.random.default_rng(seed)
    samples, records = [], []
    for case in cases:
        if not check_layout(case.problem, case.initial.layout).is_feasible:
            raise ValueError(f"invalid v020 training output for {case.group}")
        search = AxisSearch(case.problem, reference, config)
        state = search.geometry.start(case.initial.layout)
        tried = np.zeros(len(ACTIONS), dtype=bool)
        before = len(samples)
        work = {"lp_calls": 0}
        while tried.sum() < config.calls:
            menu = search.observe(state, tried)
            if not menu.mask.any():
                break
            cost = log_cost(state, case.target_metrics, search.soft_maximum)
            branches = {}
            for action in np.flatnonzero(menu.mask):
                after, _ = search.transition(state, menu, action, time.perf_counter() + config.max_seconds, work)
                history = tried.copy()
                history[action] = True
                next_menu = search.observe(after, history)
                reward = 100. * (cost - log_cost(after, case.target_metrics, search.soft_maximum))
                samples.append((menu.features, action, reward, next_menu.features, next_menu.mask))
                branches[action] = (after, reward)
            draw = rng.random()
            if draw < .5:
                chosen = max(branches, key=lambda action: branches[action][1])
            elif draw < .75:
                chosen = deterministic_action(menu)
            else:
                chosen = int(rng.choice(list(branches)))
            state = branches[chosen][0]
            tried[chosen] = True
        item = dict(group=case.group, blocks=case.blocks, transitions=len(samples) - before, **work)
        records.append(item)
        print(json.dumps(item), flush=True)
    if not samples:
        raise ValueError("no axis transitions")
    return tuple(np.stack(column) for column in zip(*samples)), records


def fit(batch, iterations, gamma):
    features, actions, rewards, next_features, next_mask = batch
    encoded = AxisPolicy.encode(features, actions)
    policy = AxisPolicy(encoded.mean(axis=0), encoded.std(axis=0).clip(.002),
                        np.zeros((3, len(encoded[0]) + 1)))
    design = policy.design(features, actions)
    targets = rewards
    regularizer = np.eye(design.shape[1]) * 5.
    regularizer[0, 0] = .02
    records, myopic = [], None
    for step in range(iterations):
        if step:
            values = np.where(next_mask, policy.values(next_features), 0.)
            targets = rewards + gamma * np.maximum(0., values.max(axis=1))
        for goal in range(3):
            mask = actions // 2 == goal
            x = design[mask]
            policy.coefficients[goal] = np.linalg.solve(
                x.T @ x + regularizer, x.T @ targets[mask])
        predicted = (design * policy.coefficients[actions // 2]).sum(axis=1)
        records.append(dict(step=step + 1, loss=float(np.mean(abs(predicted - targets)))))
        if not step:
            myopic = AxisPolicy(policy.mean, policy.scale, policy.coefficients.copy())
    return policy, myopic, records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--per-scale", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026112505)
    parser.add_argument("--calls", type=int, default=AxisConfig.calls)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=.75)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if (min(args.calls, args.per_scale, args.iterations) < 1 or not 0 <= args.gamma < 1
            or output.exists() or not output.is_relative_to(PROJECT)):
        parser.error("choose positive training counts, a valid discount and a new output inside project/")
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    warmup()
    config = AxisConfig(calls=args.calls)
    cases = V020Cases(args.data, "training", args.scales, args.per_scale, args.seed)
    started = time.perf_counter()
    batch, rows = collect(cases, load_reference_model(args.reference), config, args.seed)
    collection_seconds = time.perf_counter() - started
    model, myopic, fit_trace = fit(batch, args.iterations, args.gamma)
    model.save(output / "q.npz")
    myopic.save(output / "myopic.npz")
    counts = {}
    for action, name in enumerate(ACTIONS):
        rewards = batch[2][batch[1] == action]
        counts[name] = dict(transitions=len(rewards), positive=int((rewards > 1e-7).sum()),
                            negative=int((rewards < -1e-7).sum()))
    report = dict(
        config=asdict(config), seed=args.seed, gamma=args.gamma, iterations=args.iterations,
        source=cases.source, reference_sha256=sha256(args.reference), collection_seconds=collection_seconds,
        examples=len(batch[2]), by_action=counts, fit=fit_trace, rows=rows,
        policy_sha256=sha256(output / "q.npz"), myopic_sha256=sha256(output / "myopic.npz"),
    )
    save_json(output / "summary.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}), flush=True)


if __name__ == "__main__":
    main()

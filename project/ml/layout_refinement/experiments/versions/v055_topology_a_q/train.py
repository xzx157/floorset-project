"""Collect counterfactual search transitions with final-A labels and fit Q."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from project.scripts.experiment_store import save_json, sha256
from ..v013_calibrated_quality.objective import CalibratedObjective
from ..v020_reference_graph_ppo.runtime import load_reference_model, official_metrics
from .cases import DATA_ROOT, PROJECT, REFERENCE_MODEL, SCALES, LegalizedCases
from .policy import fit
from .search import ACTIONS, GeometrySelection, SearchBudget, TopologySearch, adaptive_action


def collect(cases, reference, budget, seed):
    if cases.source["split"] != "training":
        raise ValueError("fitted Q requires audited training cases")
    rng = np.random.default_rng(seed)
    transitions, records = [], []

    for index, item in enumerate(cases):
        problem = item.case.problem
        objective = CalibratedObjective(problem, reference)
        search = TopologySearch(problem, item.layout, objective, budget, seed + index)
        geometry = GeometrySelection(problem, item.layout, item.neural, objective, budget)
        labels = {}

        def cost(state):
            winner = geometry.choose(search.finalists(state)).winner
            # Every endpoint stays alive in the finalizer's cache for the entire case.
            key = id(winner)
            if key not in labels:
                metrics = official_metrics(item.case, winner.layout)
                if not metrics.is_feasible:
                    raise ValueError(f"invalid training endpoint for {item.case.group}")
                labels[key] = float(metrics.cost)
            return labels[key]

        state = search.initial
        before = baseline = cost(state)
        first = len(transitions)
        if state is not None:
            while (menu := search.observe(state)).mask.any():
                alternatives = {}
                for action in np.flatnonzero(menu.mask):
                    after = search.expand(state, menu, int(action))
                    value = cost(after)
                    reward = 100. * math.log(before / value)
                    following = search.observe(after)
                    transitions.append((menu.features[action], action, reward, following.features,
                                        following.mask))
                    alternatives[action] = after, value
                draw = rng.random()
                if draw < .5:
                    chosen = int(rng.choice(list(alternatives)))
                elif draw < .75:
                    chosen = adaptive_action(state, menu)
                else:
                    chosen = min(alternatives, key=lambda action: alternatives[action][1])
                state, before = alternatives[chosen]

        row = dict(group=item.case.group, blocks=item.case.blocks, legalizer_sha256=item.layout_sha256,
                   legalize_seconds=item.seconds, initial_a=baseline, final_a=before,
                   transitions=len(transitions) - first, unique_a_calls=1 + len(geometry.cache),
                   encoding_error=search.failure)
        records.append(row)
        print(json.dumps(row), flush=True)
    if not transitions:
        raise ValueError("no valid topology training transitions")
    return tuple(np.stack(values) for values in zip(*transitions)), records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026112601)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--discount", type=float, default=.8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if (min(args.per_scale, args.iterations) < 1 or not 0 <= args.discount < 1
            or output.exists() or not output.is_relative_to(PROJECT)):
        parser.error("choose positive training counts, a valid discount and a new project output")

    torch.set_num_threads(2)
    cases = LegalizedCases(args.data, "training", args.scales, args.per_scale, args.seed)
    reference = load_reference_model(args.reference)
    budget = SearchBudget()
    started = time.perf_counter()
    batch, rows = collect(cases, reference, budget, args.seed)
    collected = time.perf_counter() - started
    policy, myopic, trace = fit(batch, args.iterations, args.discount)
    output.mkdir(parents=True)
    policy.save(output / "q.npz")
    myopic.save(output / "myopic.npz")
    np.savez_compressed(output / "replay.npz", features=batch[0], actions=batch[1], rewards=batch[2],
                        next_features=batch[3], next_mask=batch[4])

    report = dict(source=cases.source, reference_sha256=sha256(args.reference),
                  budget=asdict(budget), seed=args.seed, iterations=args.iterations,
                  discount=args.discount, cases=len(rows), transitions=len(batch[1]),
                  collection_seconds=collected,
                  fit_seconds=time.perf_counter() - started - collected,
                  positive=int((batch[2] > 1e-7).sum()), negative=int((batch[2] < -1e-7).sum()),
                  by_action=dict(zip(ACTIONS, np.bincount(batch[1], minlength=len(ACTIONS)).tolist())),
                  supported=dict(zip(ACTIONS, policy.supported.tolist())),
                  fit=trace, q_sha256=sha256(output / "q.npz"),
                  myopic_sha256=sha256(output / "myopic.npz"),
                  replay_sha256=sha256(output / "replay.npz"), rows=rows)
    save_json(output / "summary.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}), flush=True)


if __name__ == "__main__":
    main()

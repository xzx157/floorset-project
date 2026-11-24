"""Fit an explicit full-cache raw-rank recovery scorer."""

import argparse
import json
from pathlib import Path

import numpy as np

from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    PROJECT,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy,
)
from project.scripts.experiment_store import sha256

from .tail_ranking import load_tail_groups
from .tail_value import TailValue, group_features


def evaluate_recovery(model, groups, policy, *, tail_start=6):
    tail_regrets, combined_regrets, tail_best, oracle_tail = [], [], [], []
    for group in groups:
        scores = model.score(group_features(group, policy))
        costs = group["costs"]
        raw_best_index = int(np.argmin(group["raw_costs"]))
        raw_best = float(costs[raw_best_index])
        eligible = np.flatnonzero(group["raw_ranks"] >= tail_start)
        if len(eligible):
            chosen = int(eligible[np.argmax(scores[eligible])])
            tail_regrets.append(float(costs[chosen] - costs.min()))
            combined_regrets.append(float(min(raw_best, costs[chosen]) - costs.min()))
            tail_best.append(bool(costs[chosen] < raw_best - 1e-9))
            oracle_tail.append(float(costs[eligible].min() - costs.min()))
        else:
            tail_regrets.append(0.)
            combined_regrets.append(float(raw_best - costs.min()))
            tail_best.append(False)
            oracle_tail.append(0.)
    return dict(
        groups=len(groups),
        tail_mean_regret=float(np.mean(tail_regrets)),
        combined_mean_regret=float(np.mean(combined_regrets)),
        tail_beats_raw=float(np.mean(tail_best)),
        oracle_tail_mean_regret=float(np.mean(oracle_tail)),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--tail-start", type=int, default=6)
    parser.add_argument("--l2", type=float, nargs="+", default=[.01, .03, .1, .3])
    parser.add_argument("--hard-weight", type=float, default=2.)
    parser.add_argument("--tail-weight", type=float, default=3.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output path inside project/")
    if args.tail_start < 0 or min(args.l2) < 0:
        parser.error("tail start and l2 must be nonnegative")
    training = load_tail_groups([args.training])
    validation = load_tail_groups([args.validation])
    policy = Policy.load(args.actor)
    if policy.metadata.get("groupflow_used") is not False:
        raise ValueError("tail recovery requires a reference-only Actor")
    trials = []
    for l2 in args.l2:
        model = TailValue.fit(
            training,
            policy,
            l2=l2,
            hard_weight=args.hard_weight,
            tail_weight=args.tail_weight,
            tail_start=args.tail_start,
            metadata=dict(
                training_labels_sha256=sha256(args.training),
                validation_labels_sha256=sha256(args.validation),
                actor_sha256=sha256(args.actor),
                groupflow_used=False,
            ),
        )
        metrics = evaluate_recovery(
            model,
            validation,
            policy,
            tail_start=args.tail_start,
        )
        trials.append((metrics["combined_mean_regret"], l2, model, metrics))
    _, l2, model, metrics = min(trials, key=lambda item: (item[0], item[1]))
    model.metadata["validation"] = metrics
    model.metadata["selected_l2"] = l2
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    report = dict(
        selected_l2=l2,
        validation=metrics,
        trials=[
            dict(l2=value, metrics=result)
            for _, value, _, result in trials
        ],
        model_sha256=sha256(output),
    )
    (output.with_suffix(".json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

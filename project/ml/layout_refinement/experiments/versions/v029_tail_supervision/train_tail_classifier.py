"""Train and calibrate a gated full-cache tail recovery classifier."""

import argparse
import json
from pathlib import Path

from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    PROJECT,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy,
)
from project.scripts.experiment_store import sha256

from .tail_ranking import load_tail_groups
from .tail_value import TailClassifier


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--tail-start", type=int, default=6)
    parser.add_argument("--l2", type=float, nargs="+", default=[.01, .03, .1, .3])
    parser.add_argument("--positive-weight", type=float)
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
        raise ValueError("tail classifier requires a reference-only Actor")
    trials = []
    for l2 in args.l2:
        model = TailClassifier.fit(
            training,
            policy,
            l2=l2,
            positive_weight=args.positive_weight,
            metadata=dict(
                training_labels_sha256=sha256(args.training),
                validation_labels_sha256=sha256(args.validation),
                actor_sha256=sha256(args.actor),
                groupflow_used=False,
            ),
        )
        calibration = model.calibrate(
            validation,
            policy,
            tail_start=args.tail_start,
        )
        trials.append((calibration["mean_regret"], l2, model, calibration))
    _, l2, model, calibration = min(trials, key=lambda item: (item[0], item[1]))
    model.metadata["selected_l2"] = l2
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    report = dict(
        selected_l2=l2,
        validation=calibration,
        threshold=model.threshold,
        trials=[
            dict(l2=value, validation=result)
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

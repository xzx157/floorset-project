"""Pretrain ECBL PPO on perturbed FloorSet references or fine-tune from v020 layouts."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
from scipy import __version__ as scipy_version

from project.scripts.experiment_store import sha256

from .cases import ReferenceCases, RejectedCase
from ..v002_fixed_rooms.checks import check_layout
from ..v003_topology_ppo.cases import InternalCases
from ..v003_topology_ppo.ppo import Policy, PPOTrainer
from ..v003_topology_ppo.search import SearchBudget, SearchConfig, TopologyRefiner


def collect_batch(cases, runner, rng, args):
    trajectories = []
    counts = Counter()
    skipped = Counter()
    steps = args.episodes * runner.config.steps_per_episode
    for _ in range(args.cases_per_update * args.attempts_per_case):
        counts["attempts"] += 1
        seed = int(rng.integers(2**31))
        try:
            problem, initial = cases.next(rng)
        except RejectedCase as exc:
            skipped[str(exc)] += 1
            continue
        except ValueError as exc:
            if str(exc) != "No nonnegative hard-feasible placement":
                raise
            skipped["v020_no_feasible_placement"] += 1
            continue
        if not check_layout(problem, initial.layout).is_feasible:
            skipped["invalid_initial_layout"] += 1
            continue
        budget = SearchBudget(max_steps=steps, max_episodes=args.episodes, seed=seed,
                              max_geometry_calls=(steps+1)*runner.config.size_trials,
                              max_seconds=args.seconds)
        result, path, bootstrap = runner.collect(problem, initial, budget)
        counts["evaluations"] += result.evaluations
        counts["geometry_calls"] += result.geometry_calls
        counts["failed_trials"] += result.failed_trials
        if not path:
            skipped[result.stop_reason] += 1
            continue
        trajectories.append((path, bootstrap))
        counts["reference_edits"] += initial.producer.get("perturbations", 0)
        if len(trajectories) == args.cases_per_update:
            break
    if not trajectories:
        raise RuntimeError(f"No trainable trajectory in {counts['attempts']} draws ({dict(skipped)})")
    return trajectories, dict(cases=len(trajectories), attempts=counts["attempts"],
                              skipped_cases=dict(skipped), evaluations=counts["evaluations"],
                              geometry_calls=counts["geometry_calls"], failed_trials=counts["failed_trials"],
                              reference_edits=counts["reference_edits"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-data", type=Path, required=True, help="audited FloorSet-Lite training root")
    parser.add_argument("--initial-source", choices=("reference", "v020"), required=True)
    parser.add_argument("--perturb-steps", type=int, default=4, help="maximum ECBL edits in reference mode")
    parser.add_argument("--init-checkpoint", type=Path, help="compatible PPO weights for a new training run")
    parser.add_argument("--output", type=Path, required=True, help="new local .npz checkpoint")
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("--cases-per-update", type=int, default=2)
    parser.add_argument("--attempts-per-case", type=int, default=4, help="draw budget per requested trajectory")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=60., help="time budget per trajectory after initialization")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=.003)
    parser.add_argument("--steps-per-episode", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--size-trials", type=int)
    parser.add_argument("--candidate-limit", type=int)
    parser.add_argument("--extend-factor", type=float)
    parser.add_argument("--z-step", type=float)
    args = parser.parse_args(argv)

    if args.output.exists():
        parser.error("choose a new output checkpoint path")
    if min(args.updates, args.cases_per_update, args.attempts_per_case, args.episodes) < 1:
        parser.error("training counts must be positive")
    if args.initial_source == "reference" and args.perturb_steps < 1:
        parser.error("--perturb-steps must be positive")
    if args.seed < 0 or not all(math.isfinite(x) and x > 0 for x in (args.seconds, args.learning_rate)):
        parser.error("training requires a nonnegative seed and positive finite seconds and learning rate")
    if np.lib.NumpyVersion(scipy_version) < "1.11.4":
        parser.error("geometry rewards require SciPy >= 1.11.4")
    manifest = args.internal_data / "manifest.json"
    for required in (manifest, args.internal_data / "split_audit.json"):
        if not required.is_file():
            parser.error(f"missing audited FloorSet data file: {required}")

    parent_sha256 = None
    if args.init_checkpoint is None:
        policy = Policy(args.seed)
    else:
        if not args.init_checkpoint.is_file():
            parser.error(f"missing PPO initialization checkpoint: {args.init_checkpoint}")
        parent = args.init_checkpoint.read_bytes()
        policy = Policy.load(BytesIO(parent))
        parent_sha256 = hashlib.sha256(parent).hexdigest()
    base = SearchConfig(**policy.metadata.get("search_config", {}))
    overrides = {name: vars(args)[name] for name in
                 ("steps_per_episode", "patience", "size_trials", "candidate_limit", "extend_factor", "z_step")
                 if vars(args)[name] is not None}
    config = replace(base, **overrides)
    if args.initial_source == "reference":
        cases = ReferenceCases(args.internal_data, steps=args.perturb_steps, extend_factor=config.extend_factor)
    else:
        cases = InternalCases(args.internal_data)
    source = dict(cases.source, dataset_manifest_sha256=sha256(manifest), training_samples=len(cases.data))
    runner = TopologyRefiner(policy, config)
    trainer = PPOTrainer(policy, args.seed, rate=args.learning_rate)
    rng = np.random.default_rng(args.seed)
    history = []
    for update in range(1, args.updates+1):
        trajectories, counts = collect_batch(cases, runner, rng, args)
        metrics = dict(update=update, **counts, **trainer.update(trajectories))
        history.append(metrics)
        print(json.dumps(metrics, allow_nan=False), flush=True)
    policy.save(args.output, dict(
        training_version="v004_floorset_training", initial_source=args.initial_source, source=source,
        init_checkpoint_sha256=parent_sha256, search_config=asdict(config), seed=args.seed,
        learning_rate=args.learning_rate, episodes=args.episodes, cases_per_update=args.cases_per_update,
        attempts_per_case=args.attempts_per_case, training_seconds_per_case=args.seconds, history=history,
    ))


if __name__ == "__main__":
    main()

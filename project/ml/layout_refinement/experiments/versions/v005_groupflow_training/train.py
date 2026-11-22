"""Fine-tune the ECBL PPO policy on GroupFlow starts from the training split."""

import argparse
from dataclasses import asdict
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy import __version__ as scipy_version

from project.ml.layout_refinement.search import SearchConfig, TopologyRefiner
from project.scripts.experiment_store import sha256
from ..v003_topology_ppo.ppo import Policy, PPOTrainer
from ..v004_floorset_training.train import collect_batch
from .cases import GroupFlowCases


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-data", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--cases-per-update", type=int, default=8)
    parser.add_argument("--attempts-per-case", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=60.)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--learning-rate", type=float, default=.0005)
    parser.add_argument("--checkpoint-every", type=int, default=4)
    args = parser.parse_args(argv)

    if min(args.updates, args.cases_per_update, args.attempts_per_case, args.episodes,
           args.checkpoint_every) < 1 or args.seed < 0:
        parser.error("training counts must be positive and seed must be nonnegative")
    if not all(math.isfinite(x) and x > 0 for x in (args.seconds, args.learning_rate)):
        parser.error("seconds and learning rate must be positive and finite")
    if np.lib.NumpyVersion(scipy_version) < "1.11.4":
        parser.error("geometry rewards require SciPy >= 1.11.4")
    checkpoints = {
        update: args.output.with_name(f"{args.output.stem}_u{update:03d}{args.output.suffix}")
        for update in range(args.checkpoint_every, args.updates, args.checkpoint_every)
    }
    checkpoints[args.updates] = args.output
    for path in checkpoints.values():
        if path.exists():
            parser.error(f"checkpoint already exists: {path}")

    parent = args.init_checkpoint.read_bytes()
    policy = Policy.load(BytesIO(parent))
    config = SearchConfig(**policy.metadata.get("search_config", {}))
    cases = GroupFlowCases(args.internal_data, "training")
    source = dict(cases.source, dataset_manifest_sha256=sha256(args.internal_data / "manifest.json"),
                  training_samples=len(cases.data))
    runner = TopologyRefiner(policy, config)
    trainer = PPOTrainer(policy, args.seed, rate=args.learning_rate)
    rng = np.random.default_rng(args.seed)
    history = []
    metadata = dict(
        training_version="v005_groupflow_training", initial_source="groupflow", source=source,
        init_checkpoint_sha256=hashlib.sha256(parent).hexdigest(), search_config=asdict(config),
        seed=args.seed, learning_rate=args.learning_rate, episodes=args.episodes,
        cases_per_update=args.cases_per_update, attempts_per_case=args.attempts_per_case,
        training_seconds_per_case=args.seconds,
    )
    for update in range(1, args.updates + 1):
        started = time.perf_counter()
        trajectories, counts = collect_batch(cases, runner, rng, args)
        metrics = dict(update=update, **counts, **trainer.update(trajectories),
                       mean_trajectory_reward=float(np.mean([
                           sum(t.reward for t in path) for path, _ in trajectories
                       ])), seconds=time.perf_counter() - started)
        history.append(metrics)
        if update in checkpoints:
            policy.save(checkpoints[update], dict(metadata, history=history))
        print(json.dumps(metrics, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

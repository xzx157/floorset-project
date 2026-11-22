"""Train PPO from dense post-sizing rewards on synthetic or audited training handoffs."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .cases import InternalCases, synthetic_case
from .ppo import Policy, PPOTrainer
from .search import SearchBudget, SearchConfig, TopologyRefiner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--internal-data", type=Path, help="audited internal manifest and shards")
    parser.add_argument("--output", type=Path, required=True, help="new local .npz checkpoint")
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("--cases-per-update", type=int, default=2)
    parser.add_argument("--blocks", type=int, default=8, help="synthetic instance size")
    parser.add_argument("--steps-per-episode", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--size-trials", type=int, default=5)
    parser.add_argument("--candidate-limit", type=int, default=8)
    parser.add_argument("--extend-factor", type=float, default=2.)
    parser.add_argument("--seconds", type=float, default=60., help="per training trajectory")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists() or min(args.updates, args.cases_per_update, args.episodes) < 1:
        parser.error("choose a new checkpoint path and positive training counts")
    config = SearchConfig(args.steps_per_episode, args.patience, args.candidate_limit,
                          args.size_trials, extend_factor=args.extend_factor)
    policy = Policy(args.seed)
    trainer = PPOTrainer(policy, args.seed)
    runner = TopologyRefiner(policy, config)
    rng = np.random.default_rng(args.seed)
    internal = InternalCases(args.internal_data) if args.internal_data else None
    source_info = internal.source if internal else dict(version="synthetic_grid/v1", blocks=args.blocks)
    steps = args.episodes * config.steps_per_episode
    history = []
    for update in range(args.updates):
        trajectories = []
        evaluations = geometry_calls = 0
        for _ in range(args.cases_per_update):
            seed = int(rng.integers(2**31))
            problem, initial = internal.next(rng) if internal else synthetic_case(args.blocks, seed)
            budget = SearchBudget(max_steps=steps, max_episodes=args.episodes, seed=seed,
                                  max_geometry_calls=(steps+1)*config.size_trials, max_seconds=args.seconds)
            result, path, bootstrap = runner.collect(problem, initial, budget)
            evaluations += result.evaluations
            geometry_calls += result.geometry_calls
            trajectories.append((path, bootstrap))
        metrics = trainer.update(trajectories)
        history.append(dict(update=update+1, evaluations=evaluations, geometry_calls=geometry_calls,
                            **metrics))
        print(json.dumps(history[-1], allow_nan=False), flush=True)
    policy.save(args.output, dict(source=source_info, search_config=asdict(config), seed=args.seed,
                                   episodes=args.episodes, cases_per_update=args.cases_per_update,
                                   training_seconds_per_case=args.seconds, history=history))


if __name__ == "__main__":
    main()

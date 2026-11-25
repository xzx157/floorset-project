"""Train v2 soft observations on audited training-split GroupFlow starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, replace
from io import BytesIO
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy import __version__ as scipy_version

from project.scripts.experiment_store import sha256
from ..v003_topology_ppo.ppo import Policy as LegacyPolicy
from ..v003_topology_ppo.search import SearchConfig
from ..v006_annealed_sizing.sizing import AnnealingConfig
from ..v007_annealed_reward_ppo.train import collect_batch
from .environment import DELTA_SOFT_FEATURES, MOVE_FEATURES, OBSERVATION_SCHEMA, SOFT_FEATURES, STATE_FEATURES
from .policy import Policy, PPOTrainer
from .search import AnnealedTopologyRefiner


def initial_policy(path, seed):
    if path is None:
        return Policy(seed), None
    parent = path.read_bytes()
    with np.load(BytesIO(parent), allow_pickle=False) as archive:
        previous_format = json.loads(archive["info"].item())["format"]
    if previous_format == LegacyPolicy.format:
        policy = Policy.from_legacy(LegacyPolicy.load(BytesIO(parent)))
    elif previous_format == Policy.format:
        policy = Policy.load(BytesIO(parent))
    else:
        raise ValueError(f"unsupported initialization format: {previous_format}")
    return policy, previous_format


def observation_metrics(trajectories):
    states = np.array([t.state for path, _ in trajectories for t in path])
    moves = np.concatenate([t.moves for path, _ in trajectories for t in path])
    soft_columns = [STATE_FEATURES.index(name) for name in SOFT_FEATURES]
    delta_columns = [MOVE_FEATURES.index(name) for name in DELTA_SOFT_FEATURES]
    return dict(
        soft_observation_min=states[:, soft_columns].min(axis=0).tolist(),
        soft_observation_max=states[:, soft_columns].max(axis=0).tolist(),
        candidates_with_soft_changes=int((np.abs(moves[:, delta_columns]) > 1e-12).any(axis=1).sum()),
        candidate_rows=len(moves),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-data", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--cases-per-update", type=int, default=8)
    parser.add_argument("--attempts-per-case", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--steps-per-episode", type=int)
    parser.add_argument("--seconds-per-evaluation", type=float, default=2.)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--learning-rate", type=float, default=.0005)
    parser.add_argument("--checkpoint-every", type=int, default=4)
    args = parser.parse_args(argv)
    if min(args.updates, args.cases_per_update, args.attempts_per_case, args.episodes,
           args.workers, args.checkpoint_every) < 1 or args.seed < 0:
        parser.error("training counts must be positive and seed nonnegative")
    if args.steps_per_episode is not None and args.steps_per_episode < 1:
        parser.error("steps per episode must be positive")
    if not all(math.isfinite(x) and x > 0 for x in (args.seconds_per_evaluation, args.learning_rate)):
        parser.error("seconds and learning rate must be positive and finite")
    if np.lib.NumpyVersion(scipy_version) < "1.11.4":
        parser.error("geometry rewards require SciPy >= 1.11.4")
    checkpoints = {update: args.output.with_name(f"{args.output.stem}_u{update:03d}{args.output.suffix}")
                   for update in range(args.checkpoint_every, args.updates, args.checkpoint_every)}
    checkpoints[args.updates] = args.output
    if any(path.exists() for path in checkpoints.values()):
        parser.error("choose new output checkpoints; existing weights are never replaced")

    policy, parent_format = initial_policy(args.init_checkpoint, args.seed)
    config = SearchConfig(**policy.metadata.get("search_config", {}))
    if args.steps_per_episode is not None:
        config = replace(config, steps_per_episode=args.steps_per_episode)
    annealing = AnnealingConfig(**policy.metadata["annealing_config"]) if "annealing_config" in policy.metadata else (
        AnnealingConfig(initial_temperature=1e-9, final_temperature=1e-9))
    runner = AnnealedTopologyRefiner(policy, config, annealing=annealing)
    trainer = PPOTrainer(policy, args.seed, rate=args.learning_rate)
    rng = np.random.default_rng(args.seed)
    from ..v007_annealed_reward_ppo.cases import LazyGroupFlowCases
    cases = LazyGroupFlowCases(args.internal_data, "training")
    source = dict(cases.source, dataset_manifest_sha256=sha256(args.internal_data / "manifest.json"),
                  training_samples=len(cases.data))
    metadata = dict(
        training_version="v010_soft_observation", observation_schema=OBSERVATION_SCHEMA,
        initial_source="groupflow", source=source, search_config=asdict(config),
        reward_evaluator="v006_annealed_sizing", annealing_config=asdict(annealing),
        init_checkpoint_sha256=sha256(args.init_checkpoint) if args.init_checkpoint else None,
        init_checkpoint_format=parent_format,
        observation_migration=policy.metadata.get("observation_migration"),
        seed=args.seed, learning_rate=args.learning_rate, episodes=args.episodes,
        cases_per_update=args.cases_per_update, attempts_per_case=args.attempts_per_case,
        seconds_per_evaluation=args.seconds_per_evaluation, workers=args.workers,
    )
    actor_columns = [MOVE_FEATURES.index(name) for name in SOFT_FEATURES + DELTA_SOFT_FEATURES]
    critic_columns = [STATE_FEATURES.index(name) for name in SOFT_FEATURES]
    initial_actor = policy.parameters["actor_w"][actor_columns].copy()
    initial_critic = policy.parameters["critic_w"][critic_columns].copy()
    print(json.dumps(dict(stage="training", updates=args.updates, settings=metadata)), flush=True)
    history = []
    context = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else nullcontext()
    with context as pool:
        for update in range(1, args.updates + 1):
            started = time.perf_counter()
            trajectories, counts = collect_batch(cases, runner, rng, args, pool)
            metrics = dict(update=update, **counts, **observation_metrics(trajectories),
                           **trainer.update(trajectories),
                           mean_trajectory_reward=float(np.mean([
                               sum(t.reward for t in path) for path, _ in trajectories])),
                           seconds=time.perf_counter() - started,
                           new_actor_input_change=float(np.linalg.norm(
                               policy.parameters["actor_w"][actor_columns] - initial_actor)),
                           new_critic_input_change=float(np.linalg.norm(
                               policy.parameters["critic_w"][critic_columns] - initial_critic)))
            history.append(metrics)
            if update in checkpoints:
                policy.save(checkpoints[update], dict(metadata, history=history))
            print(json.dumps(metrics, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

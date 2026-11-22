"""Continue ECBL PPO training with the v006 sizing evaluator for every reward."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy import __version__ as scipy_version

from project.scripts.experiment_store import sha256
from ..v002_fixed_rooms.checks import check_layout
from ..v003_topology_ppo.ppo import Policy, PPOTrainer
from ..v003_topology_ppo.search import SearchBudget, SearchConfig
from ..v006_annealed_sizing.search import AnnealedTopologyRefiner
from ..v006_annealed_sizing.sizing import AnnealingConfig


def collect_rollout(runner, problem, initial, budget):
    result, path, bootstrap = runner.collect(problem, initial, budget)
    return path, bootstrap, dict(
        evaluations=result.evaluations, size_trials=result.size_trials, lp_calls=result.lp_calls,
        scored_proposals=result.diagnostics["annealing"]["scored_proposals"],
        failed_trials=result.failed_trials, feasible_endpoints=result.feasible_endpoints,
        blocks=problem.block_count, stop_reason=result.stop_reason,
    )


def collect_batch(cases, runner, rng, args, pool):
    paths = []
    counts = Counter()
    stops = Counter()
    skipped = Counter()
    sizes = []
    steps = args.episodes * runner.config.steps_per_episode
    draw_limit = args.cases_per_update * args.attempts_per_case
    while len(paths) < args.cases_per_update and counts["attempts"] < draw_limit:
        jobs = []
        planned = min(args.cases_per_update - len(paths), draw_limit - counts["attempts"])
        for _ in range(planned):
            counts["attempts"] += 1
            seed = int(rng.integers(2**31))
            problem, initial = cases.next(rng)
            if not check_layout(problem, initial.layout).is_feasible:
                skipped["invalid_initial_layout"] += 1
                continue
            budget = SearchBudget(
                max_steps=steps, max_episodes=args.episodes, seed=seed,
                max_geometry_calls=(steps + 1) * runner.annealing.lp_trials,
                max_seconds=(steps + 1) * args.seconds_per_evaluation,
            )
            call = (runner, problem, initial, budget)
            jobs.append(pool.submit(collect_rollout, *call) if pool else collect_rollout(*call))
        for job in jobs:
            path, bootstrap, metrics = job.result() if pool else job
            stop = metrics.pop("stop_reason")
            blocks = metrics.pop("blocks")
            counts.update(metrics)
            stops[stop] += 1
            if not path:
                skipped[stop] += 1
                continue
            sizes.append(blocks)
            counts["short_trajectories"] += int(len(path) < steps)
            paths.append((path, bootstrap))
    if not paths:
        raise RuntimeError(f"No usable trajectories in {counts['attempts']} draws: {dict(skipped)}")
    return paths, dict(counts, cases=len(paths), skipped_cases=dict(skipped), stop_reasons=dict(stops),
                       min_blocks=min(sizes), max_blocks=max(sizes))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-data", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--cases-per-update", type=int, default=8)
    parser.add_argument("--attempts-per-case", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--seconds-per-evaluation", type=float, default=2.)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--learning-rate", type=float, default=.0005)
    parser.add_argument("--checkpoint-every", type=int, default=4)
    args = parser.parse_args(argv)

    if min(args.updates, args.cases_per_update, args.attempts_per_case, args.episodes,
           args.workers, args.checkpoint_every) < 1 or args.seed < 0:
        parser.error("training counts must be positive and seed must be nonnegative")
    if not all(math.isfinite(x) and x > 0 for x in (args.seconds_per_evaluation, args.learning_rate)):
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
    annealing = AnnealingConfig(initial_temperature=1e-9, final_temperature=1e-9)
    runner = AnnealedTopologyRefiner(policy, config, annealing=annealing)
    trainer = PPOTrainer(policy, args.seed, rate=args.learning_rate)
    rng = np.random.default_rng(args.seed)

    # The subprocesses only score prepared inputs and need no copy of the dataset.
    from .cases import LazyGroupFlowCases

    cases = LazyGroupFlowCases(args.internal_data, "training")
    source = dict(cases.source, dataset_manifest_sha256=sha256(args.internal_data / "manifest.json"),
                  training_samples=len(cases.data))
    metadata = dict(
        training_version="v007_annealed_reward_ppo", initial_source="groupflow", source=source,
        init_checkpoint_sha256=hashlib.sha256(parent).hexdigest(), search_config=asdict(config),
        reward_evaluator="v006_annealed_sizing", annealing_config=asdict(annealing),
        seed=args.seed, learning_rate=args.learning_rate, episodes=args.episodes,
        cases_per_update=args.cases_per_update, attempts_per_case=args.attempts_per_case,
        seconds_per_evaluation=args.seconds_per_evaluation, workers=args.workers,
    )
    print(json.dumps(dict(stage="training", updates=args.updates, settings=metadata), allow_nan=False),
          flush=True)
    history = []
    context = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else nullcontext()
    with context as pool:
        for update in range(1, args.updates + 1):
            started = time.perf_counter()
            trajectories, counts = collect_batch(cases, runner, rng, args, pool)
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

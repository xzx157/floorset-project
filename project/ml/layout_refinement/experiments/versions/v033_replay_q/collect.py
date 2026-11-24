"""Collect continuous local-search trajectories with immediate post-sizing rewards."""

import argparse
from pathlib import Path
import json
import time

import numpy as np

from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
)
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import (
    AnnealingConfig,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search import (
    GuidedSearchConfig,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    DATA_ROOT,
    DEFAULT_PERTURB_STEPS,
    PROJECT,
    REFERENCE_MODEL,
    ReferenceGraphCases,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    load_reference_model,
    load_reference_policy,
)
from project.ml.layout_refinement.experiments.versions.v022_structural_actor_ppo.observation import (
    Policy,
)
from project.ml.layout_refinement.experiments.versions.v024_cross_menu_ranker.guide import (
    CrossMenuGuide,
)
from project.scripts.experiment_store import sha256

from .trajectory import collect_episode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--split", choices=("training", "validation"), required=True)
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=2)
    parser.add_argument("--episodes-per-case", type=int, default=1)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--menu-size", type=int, default=8)
    parser.add_argument("--guided-swaps", type=int, default=8)
    parser.add_argument("--steps-per-episode", type=int, default=8)
    parser.add_argument("--max-depth", type=int, default=16)
    parser.add_argument("--extend-factor", type=float, default=2.)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--epsilon", type=float, default=.25)
    parser.add_argument("--geometry-seconds", type=float, default=120.)
    parser.add_argument("--per-lp-seconds", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    if (
        min(
            args.per_scale,
            args.episodes_per_case,
            args.steps,
            args.menu_size,
            args.guided_swaps,
            args.proposals,
        ) < 1
        or not 0 <= args.epsilon <= 1
    ):
        parser.error("invalid trajectory collection configuration")
    output.mkdir(parents=True)
    cases = ReferenceGraphCases(
        args.data,
        args.split,
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.seed,
    )
    if args.actor is None:
        policy = Policy.from_v2(load_reference_policy()[0])
        actor_sha = None
    else:
        policy = Policy.load(args.actor)
        if policy.metadata.get("groupflow_used") is not False:
            raise ValueError("trajectory collection requires a reference-only Actor")
        actor_sha = sha256(args.actor)
    args._guide = CrossMenuGuide(
        policy,
        load_reference_model(args.reference_model),
        actor_slots=0,
        config=GuidedSearchConfig(use_policy=False, use_prediction=False, finalists=6),
        annealing=AnnealingConfig(proposals=args.proposals, lp_trials=4),
    )
    rows, episodes, skipped = [], [], {}
    started = time.perf_counter()
    for repeat in range(args.episodes_per_case):
        for position in range(len(cases)):
            episode_seed = args.seed + repeat * 10007 + position
            try:
                case = cases.case_at(position, np.random.default_rng(episode_seed))
            except RejectedCase as exc:
                skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
                continue
            transitions, episode = collect_episode(
                case,
                policy,
                args._guide.reference_model,
                args,
                seed=episode_seed,
            )
            episode["episode_seed"] = episode_seed
            rows.extend(transitions)
            episodes.append(episode)
            print(json.dumps(episode, allow_nan=False), flush=True)
    if not rows:
        raise RuntimeError("no trajectory transitions collected")
    with (output / "transitions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    summary = dict(
        split=args.split,
        groupflow_used=False,
        source="continuous_reference_perturbed_local_search",
        groups=len(episodes),
        transitions=len(rows),
        lp_calls=sum(episode["lp_calls"] for episode in episodes),
        skipped=skipped,
        actor_sha256=actor_sha,
        reference_model_sha256=sha256(args.reference_model),
        transitions_sha256=sha256(output / "transitions.jsonl"),
        elapsed_seconds=time.perf_counter() - started,
        arguments={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key != "_guide"
        },
    )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (output / "episodes.json").write_text(
        json.dumps(episodes, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

"""Train finite-horizon fitted Q heads on complete training-only probe menus."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from project.scripts.experiment_store import sha256
from .data import iter_starts, perturb
from .policy import fit
from .search import RoomProbes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--starts", type=Path, required=True)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--budget", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--augment", type=int, default=2)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    episodes = []
    counts = {"original": Counter(), "perturbed": Counter()}
    for case, x, row in iter_starts(args.starts, "training"):
        roots = [x, *perturb(case.problem, x, rng, args.augment)]
        for index, root in enumerate(roots):
            record = counts["perturbed" if index else "original"]
            record["starts"] += 1
            env = RoomProbes(case.problem, root)
            if not env.actions:
                continue
            gains = np.zeros(len(env.actions))
            for i in range(len(gains)):
                result = env.probe(i)
                if result:
                    _, bound, kind = result
                    gains[i] = (1. - bound) * 100.
                    record[kind] += 1
            episodes.append((env.features, gains))
            record["menus"] += 1
            record["actions"] += len(gains)
            record["hits"] += int(np.count_nonzero(gains))
            record["solvable"] += int(gains.any())
    policy, stats = fit(episodes, args.budget, args.seed)
    args.policy.parent.mkdir(exist_ok=True, parents=True)
    policy.save(args.policy)
    report = dict(split="training", starts_sha256=sha256(args.starts / "starts.json"),
                  policy_sha256=sha256(args.policy), augment=args.augment, counts=counts, fit=stats)
    print(json.dumps(report, indent=2))
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()

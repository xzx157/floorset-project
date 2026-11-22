"""Run endpoint-only search on a stage-one JSON handoff or an explicit synthetic fixture."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .cases import synthetic_case
from .search import InitialPlacement, SearchBudget, TopologyRefiner
from ..v001_lp_geometry.contracts import ProblemInput


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="JSON with problem and initial fields")
    source.add_argument("--synthetic-blocks", type=int)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=64)
    parser.add_argument("--max-episodes", type=int, default=8)
    parser.add_argument("--max-geometry-calls", type=int, default=400)
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="optional new JSON file including the best coordinates")
    args = parser.parse_args()
    if args.input:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        problem = ProblemInput.from_solve(**payload["problem"])
        initial = InitialPlacement(**payload["initial"])
    else:
        problem, initial = synthetic_case(args.synthetic_blocks, args.seed)
    search = TopologyRefiner.from_checkpoint(args.checkpoint)
    budget = SearchBudget(max_steps=args.max_steps, max_episodes=args.max_episodes,
                          max_geometry_calls=args.max_geometry_calls, max_seconds=args.seconds, seed=args.seed)
    result = asdict(search.refine(problem, initial, budget))
    layout = result.pop("layout")
    print(json.dumps(result, allow_nan=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(dict(layout=layout.tolist(), **result), out, allow_nan=False)


if __name__ == "__main__":
    main()

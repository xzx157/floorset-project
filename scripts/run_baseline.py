"""Run the unmodified official CLI with bounded CPU threads and fixed seeds.

Example (from repository root):
  python scripts/run_baseline.py --threads 2 --seed 20261011 -- \
    --evaluate iccad2026contest/my_optimizer.py --data-path . --test-id 0

Arguments after ``--`` go to the official evaluator. Paths are relative to
the caller's current directory, exactly as with the official CLI.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import runpy
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("contest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")

    forwarded = args.contest_args
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    if not forwarded:
        parser.error("Supply official evaluator arguments after --")

    # Set these before importing numerical libraries. This does not change
    # the baseline algorithm or the official scoring implementation.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    os.environ["MPLBACKEND"] = "Agg"

    import numpy as np
    import torch

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    contest_dir = Path(__file__).resolve().parents[1] / "iccad2026contest"
    sys.path.insert(0, str(contest_dir))
    sys.argv = [str(contest_dir / "iccad2026_evaluate.py"), *forwarded]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()

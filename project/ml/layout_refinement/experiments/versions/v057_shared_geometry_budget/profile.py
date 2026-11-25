"""Measure unmodified v020 geometry on audited internal training cases."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from project.ml.layout_refinement.geometry import check_layout
from project.scripts.experiment_store import save_json
from ..v052_legalize_topology_geometry_ab.pipeline import geometry_a
from ..v055_topology_a_q.cases import DATA_ROOT, PROJECT, SCALES, LegalizedCases


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--per-scale", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026112631)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if args.per_scale < 1 or output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a positive sample count and a new output inside project/")

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cases = LegalizedCases(args.data, "training", SCALES, args.per_scale, args.seed)
    rows = []
    for item in cases:
        started = time.perf_counter()
        result = geometry_a(item.case.problem, item.layout, item.neural)
        feasible = check_layout(item.case.problem, result.layout).is_feasible
        row = {
            "group": item.case.group, "blocks": item.case.blocks,
            "legalizer_sha256": item.layout_sha256, "feasible": bool(feasible),
            "seconds": time.perf_counter() - started,
            "polish_seconds": result.diagnostics["polish"]["seconds"],
            "shape_seconds": result.diagnostics["neighborhood"]["seconds"],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    factors = {
        field: float(np.quantile([row[field] / row["blocks"] for row in rows], .75))
        for field in ("seconds", "polish_seconds")
    }
    summary = {
        "source": cases.source, "cases": len(rows), "seed": args.seed, "scales": SCALES,
        "per_scale": args.per_scale, "time_quantile": .75,
        "seconds_per_block": factors["seconds"],
        "polish_seconds_per_block": factors["polish_seconds"],
        "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, summary)
    print(json.dumps(factors), flush=True)
    return 0 if all(row["feasible"] for row in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())

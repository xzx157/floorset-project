"""Collect immutable training/validation starts from the frozen v159 CPU solver."""

import argparse
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch

from ..v048_operator_q.cases import DATA_ROOT, SCALES
from ..v053_topology_a_ranker.collection import selected_cases, build_case
from project.ml.initial_placement.experiments.versions.v159_boundary_slack.my_optimizer import MyOptimizer
from project.ml.layout_refinement.geometry import check_layout, evaluate_soft_constraints


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["training", "validation"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--per-scale", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    data, selected = selected_cases(DATA_ROOT, args.split, SCALES, args.per_scale, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    solver = MyOptimizer()
    report = dict(split=args.split, seed=args.seed, per_scale=args.per_scale,
                  split_audit=data.split_audit_sha256,
                  checkpoint=solver.legalizer.checkpoint_sha256, rows=[])
    for shard, index in selected:
        case, inputs = build_case(data, shard, index)
        start = time.perf_counter()
        layout = np.asarray(solver.solve(*inputs))
        seconds = time.perf_counter() - start
        assert check_layout(case.problem, layout).is_feasible and np.min(layout[:, :2]) >= 0.
        soft = evaluate_soft_constraints(case.problem, layout)
        row = dict(group=case.group, blocks=case.blocks, shard=shard, index=index,
                   seconds=seconds, boundary=soft.boundary_violations,
                   grouping=soft.grouping_violations, mib=soft.mib_violations)
        report['rows'].append(row)
        np.save(args.output / f"{shard}_{index}.npy", layout, allow_pickle=False)
        print(len(report['rows']), case.blocks, row['boundary'], row['grouping'], round(seconds, 3),
              flush=True)
        (args.output / 'progress.json').write_text(json.dumps(report), encoding='utf-8')
    (args.output / 'starts.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == "__main__":
    main()

"""Profile full solves on audited internal validation; never fit on public data."""
import argparse
import cProfile
import importlib
import io
import json
from pathlib import Path
import pstats
import sys
import time

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / 'iccad2026contest'))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version', default='v050_ecbl_slot_search')
    p.add_argument('--per-scale', type=int, default=1)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    output = a.output.resolve()
    assert output.is_relative_to(ROOT/'project') and not output.exists()
    import numpy as np
    import torch
    from project.ml.layout_refinement.experiments.versions.v053_topology_a_ranker.collection import selected_cases, build_case
    from project.ml.layout_refinement.experiments.versions.v048_operator_q.cases import DATA_ROOT, SCALES
    from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import official_metrics
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    data, selected = selected_cases(DATA_ROOT, 'validation', SCALES, a.per_scale, 2026120301)
    module = importlib.import_module('project.ml.initial_placement.experiments.versions.'+a.version+'.my_optimizer')
    solver = module.MyOptimizer()
    profiler = cProfile.Profile()
    rows = []
    for shard, index in selected:
        case, args = build_case(data, shard, index)
        torch.cuda.synchronize()
        started = time.perf_counter()
        if a.profile: profiler.enable()
        layout = solver.solve(*args)
        if a.profile: profiler.disable()
        torch.cuda.synchronize()
        seconds = time.perf_counter()-started
        metric = official_metrics(case, layout)
        assert metric.is_feasible
        rows.append(dict(group=case.group, blocks=case.problem.block_count, seconds=seconds,
                         cost=metric.cost, layout=layout, diagnostics=solver.last_diagnostics))
        print(case.group, case.problem.block_count, round(seconds,4), metric.cost, flush=True)
    stream = io.StringIO()
    if a.profile: pstats.Stats(profiler,stream=stream).sort_stats('cumulative').print_stats(100)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(version=a.version, split='internal_validation',
        split_audit_sha256=data.split_audit_sha256, profiled=a.profile,
        total_seconds=sum(r['seconds'] for r in rows), rows=rows, profile=stream.getvalue()),indent=2)+'\n')
    print(stream.getvalue(),flush=True)

if __name__ == '__main__': main()

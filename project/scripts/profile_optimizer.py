"""Audit solve-only timing and synchronized phase timing without editing a solver."""

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'iccad2026contest')]

import numpy as np
import torch
from iccad2026_evaluate import ContestEvaluator, compute_cost, compute_total_score


def statistics_seconds(values):
    values = np.asarray(values, dtype=float)
    return dict(total=float(values.sum()), mean=float(values.mean()),
                median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                maximum=float(values.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--optimizer', type=Path, required=True)
    parser.add_argument('--summary', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case-ids', type=int, nargs='+', default=[0, 49, 99])
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--internal-holdout', action='store_true', help='Profile original held-out layouts instead of public validation')
    args = parser.parse_args()
    if args.repeat < 1 or any(i < 0 or i > 99 for i in args.case_ids):
        parser.error('Positive repeat and case IDs 0..99 required')
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT / 'project'):
        parser.error('Output must be a new file inside project/')
    torch.set_num_threads(2)
    torch.manual_seed(20261011)
    np.random.seed(20261011)
    spec = importlib.util.spec_from_file_location('profiled_solver', args.optimizer.resolve())
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    began = time.perf_counter()
    optimizer = module.MyOptimizer()
    if optimizer.device.type == 'cuda':
        torch.cuda.synchronize(optimizer.device)
    initialization = time.perf_counter() - began

    def synchronize():
        if optimizer.device.type == 'cuda':
            torch.cuda.synchronize(optimizer.device)

    def load_input(case):
        if args.internal_holdout:
            for index, (shard_id, layout) in enumerate(internal.indices):
                if internal.records[shard_id]['blocks'] == case+21 and layout == 6:
                    sample = internal[index]
                    shard = internal.shards[shard_id]
                    block = shard[0][layout]
                    valid = block[:, 0] > 0
                    flags=block[valid,1:]
                    target=shard[5][layout][valid][:,[2,3,0,1]].float()
                    known=allowed_geometry(target,flags)
                    return (len(sample['areas']), block[valid, 0], shard[1][layout],
                            shard[2][layout], shard[3][layout], flags,known)
            raise ValueError('No internal held-out layout at requested block count')
        sample = evaluator.dataset[case]
        areas, b2b, p2b, pins, flags = sample['input']
        n = int((areas != -1).sum())
        _, target = evaluator._extract_baseline(case, sample['label'], b2b, p2b, pins, n)
        known = torch.full((n, 4), -1.)
        for i in range(n):
            if flags[i, 1] != 0:
                known[i] = torch.tensor(target[i])
            elif flags[i, 0] != 0:
                known[i, 2:] = torch.tensor(target[i][2:])
        return (n, areas, b2b, p2b, pins, flags, known)

    if args.internal_holdout:
        from project.ml.initial_placement.transformer_dataset import LayoutDataset,allowed_geometry
        internal = LayoutDataset(ROOT/'project/ml/initial_placement/data/transformer', 'validation')
    else:
        evaluator = ContestEvaluator(str(ROOT), verbose=False)
        evaluator._load_dataset()
    samples = {i: load_input(i) for i in args.case_ids}
    ordinary = []
    for repetition in range(args.repeat):
        for case in args.case_ids:
            synchronize()
            began = time.perf_counter()
            optimizer.solve(*samples[case])
            synchronize()
            ordinary.append(dict(case=case, repetition=repetition,
                                 seconds=time.perf_counter()-began,
                                 diagnostics=dict(optimizer.last_diagnostics)))
    measured = defaultdict(float)
    originals = []

    def wrap(owner, name, label, cuda=False):
        original = getattr(owner, name)
        originals.append((owner, name, original))

        def timed(*a, **kw):
            if cuda:
                synchronize()
            began = time.perf_counter()
            try:
                return original(*a, **kw)
            finally:
                if cuda:
                    synchronize()
                measured[label] += time.perf_counter()-began
        setattr(owner, name, timed)

    geometry = sys.modules[module.legalize.__module__]
    conic_module=sys.modules[geometry.repair.__module__] if hasattr(geometry,'repair') else None
    for name in ['encode', 'collate', 'decode', 'legalize']:
        wrap(module, name, name, cuda=name == 'decode')
    wrap(optimizer.model, 'forward', 'network', cuda=True)
    if hasattr(module,'polish'):
        wrap(module,'polish','guarded_polish')
    for name in ['greedy', 'project', 'flexible_projection', 'input_quality', 'repair_group_contacts',
                 'optimize','repair','boundary_polish','group_tree']:
        if hasattr(geometry, name):
            wrap(geometry, name, 'legalize.'+name)
    if hasattr(geometry, 'compact'):
        wrap(geometry, 'compact', 'legalize.compact')
    if conic_module is not None and hasattr(conic_module,'accumulate_wire'):
        wrap(conic_module,'accumulate_wire','repair.wire_quadratic')
    profiles = []
    try:
        for case in args.case_ids:
            measured.clear()
            synchronize()
            began = time.perf_counter()
            optimizer.solve(*samples[case])
            synchronize()
            profiles.append(dict(case=case, total_seconds=time.perf_counter()-began,
                                 inclusive_phase_seconds=dict(measured),
                                 diagnostics=dict(optimizer.last_diagnostics)))
    finally:
        for owner, name, original in reversed(originals):
            setattr(owner, name, original)

    report = dict(optimizer=str(args.optimizer), optimizer_sha256=hashlib.sha256(args.optimizer.read_bytes()).hexdigest(),
                  python=sys.version, platform=platform.platform(), torch=str(torch.__version__),
                  device=str(optimizer.device), hardware=optimizer.device_name,
                  gpu_visibility=os.environ.get('CUDA_VISIBLE_DEVICES'), cpu_threads=2,
                  initialization_seconds=initialization, synchronized_solve_runs=ordinary,
                  sample_source='Original internal held-out layouts, index 6' if args.internal_holdout else 'Public validation',
                  instrumented_profiles=profiles,
                  timing_scope='Solve only; initialization and data loading excluded. Phase timers add instrumentation overhead; nested phases are inclusive, not additive.',
                  score_scope='Official local RuntimeFactor=1; scenario scores are hypothetical, not leaderboard scores.')
    if args.summary:
        previous = json.loads(args.summary.read_text(encoding='utf-8'))
        cases = previous['cases']
        report['archived_solve_seconds'] = statistics_seconds([r['runtime_seconds'] for r in cases])
        report['archived_pipeline_wall_seconds'] = previous['wall_seconds']
        report['archived_local_score'] = previous['total_score']
        # Runtime-free quality/violation values are in the paired diagnostics.
        diagnostic = json.loads(args.summary.with_name('diagnostics.json').read_text(encoding='utf-8'))
        report['runtime_ratio_scenarios'] = [dict(your_time_over_submission_median=ratio,
            score=compute_total_score([compute_cost(r['hpwl_gap'], r['area_gap'], r['violations_relative'],
                                                   ratio, r['is_feasible']) for r in diagnostic],
                                      [r['block_count'] for r in cases]))
            for ratio in (0.25, 0.5, 1., 2., 4., 8.)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

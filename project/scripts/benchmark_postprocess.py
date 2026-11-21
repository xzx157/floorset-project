"""Pair new postprocessing against saved internal layouts; never public inputs."""

import argparse
from dataclasses import asdict
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'iccad2026contest')]
import numpy as np
import torch
from iccad2026_evaluate import evaluate_solution, compute_total_score
from project.ml.initial_placement.transformer_dataset import LayoutDataset, allowed_geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--baseline-version', default='v008_guarded_polish')
    parser.add_argument('--version', required=True)
    parser.add_argument('--budget-per-module', type=float, default=.004)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--min-blocks', type=int, default=0)
    parser.add_argument('--neural-input', action='store_true', help='Reconstruct original Transformer output for a learned proxy; fixture inference excluded from extra postprocessing time')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT/'project'):
        parser.error('Use a new output file under project/')
    baseline = json.loads(args.baseline.read_text())
    if not baseline['scope'].startswith('Internal held-out') or baseline['arguments']['mib_policy'] != 'original':
        parser.error('This tool only accepts audited original internal validation records')
    torch.set_num_threads(2)
    dataset = LayoutDataset(ROOT/'project/ml/initial_placement/data/transformer', 'validation')
    shards = {r['sha256']: i for i, r in enumerate(dataset.records)}
    allowed = set(dataset.indices)
    version = ROOT/'project/ml/initial_placement/experiments/versions'/args.version
    module = importlib.import_module('project.ml.initial_placement.experiments.versions.'+args.version+'.neighborhood')
    predictor = None
    if args.neural_input:
        entry = importlib.import_module('project.ml.initial_placement.experiments.versions.'+args.version+'.my_optimizer')
        predictor = entry.MyOptimizer()
        encoder = importlib.import_module('project.ml.initial_placement.experiments.versions.'+args.version+'.input')
        decoder = importlib.import_module('project.ml.initial_placement.experiments.versions.'+args.version+'.output')
    records = []
    for record in baseline['records']:
        n = record['blocks']
        if n < args.min_blocks: continue
        sid, layout = shards[record['shard_sha256']], record['layout_index']
        assert (sid, layout) in allowed
        shard = dataset.shards[sid]; block = shard[0][layout]; valid = block[:, 0] > 0
        areas, flags = block[valid, 0], block[valid, 1:]
        target = shard[5][layout][valid][:, [2, 3, 0, 1]].float()
        known = allowed_geometry(target, flags)
        b2b, p2b, pins = [shard[j][layout] for j in (1, 2, 3)]
        old = record['results'][args.baseline_version]
        keyword = {}
        if predictor is not None:
            with torch.inference_mode():
                sample = encoder.encode(areas, b2b, p2b, pins, flags, known)
                batch = {k: v.to(predictor.device) for k, v in encoder.collate([sample]).items()}
                raw = decoder.decode(predictor.model(batch), batch)[0].cpu().numpy()*float(sample['scale'])
            keyword['neural_rectangles'] = raw
        began = time.perf_counter()
        result, diagnostics = module.refine(old['positions'], areas.numpy(), flags.numpy(), known.numpy(),
                            b2b.numpy(), p2b.numpy(), pins.numpy(), args.budget_per_module*n, **keyword)
        seconds = time.perf_counter()-began
        reference = shard[6][layout].reshape(-1)
        score = evaluate_solution(dict(positions=result, runtime=1.),
                dict(area_baseline=float(reference[0]), hpwl_baseline=float(reference[-2]+reference[-1])),
                flags, b2b, p2b, pins, areas, target.tolist(), median_runtime=1.)
        item = dict(blocks=n, shard_sha256=record['shard_sha256'], layout_index=layout, baseline=old,
                    result=dict(metrics=asdict(score), seconds=seconds, positions=result, diagnostics=diagnostics))
        records.append(item)
        print(json.dumps(dict(n=n, layout=layout, old=old['metrics']['cost'], new=score.cost, seconds=seconds,
                              feasible=score.is_feasible, accepted=diagnostics['accepted'])), flush=True)
        if args.limit and len(records) >= args.limit: break
    blocks = [r['blocks'] for r in records]
    aggregate = dict(cases=len(records), feasible=sum(r['result']['metrics']['is_feasible'] for r in records),
        old=compute_total_score([r['baseline']['metrics']['cost'] for r in records], blocks),
        new=compute_total_score([r['result']['metrics']['cost'] for r in records], blocks),
        seconds=sum(r['result']['seconds'] for r in records),
        improved=sum(r['result']['metrics']['cost'] < r['baseline']['metrics']['cost']-1e-9 for r in records),
        regressed=sum(r['result']['metrics']['cost'] > r['baseline']['metrics']['cost']+1e-9 for r in records))
    output = dict(scope='Internal held-out original layouts only; quality-only paired postprocessing study. Not full solve timing.',
        arguments=vars(args) | {'baseline': str(args.baseline), 'output': str(args.output)},
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in version.glob('*.py')},
        baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(), aggregate=aggregate, records=records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2)+'\n')
    print('AGGREGATE', json.dumps(aggregate), flush=True)


if __name__ == '__main__': main()

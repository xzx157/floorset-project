"""Compare solvers on internal held-out original shards, never public validation."""

import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'iccad2026contest')]
import numpy as np
import torch
from iccad2026_evaluate import evaluate_solution, compute_total_score
from project.ml.initial_placement.transformer_dataset import LayoutDataset,allowed_geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--versions', nargs='+', required=True)
    parser.add_argument('--scales', type=int, nargs='+', default=[21, 40, 60, 80, 101, 120])
    parser.add_argument('--per-scale', type=int, default=2)
    parser.add_argument('--offset', type=int, default=0, help='Skip this many layouts of each held-out shard')
    parser.add_argument('--compatible-mib', action='store_true', help='Input-only filter for jointly compatible MIB area/dimension constraints')
    parser.add_argument('--mib-policy', choices=['original','compatible-partition','area-cohorts'], default='original',
                        help='Explicit input-only task variant; never used for official public inputs')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--keep-errors',action='store_true',help='Record solver exceptions as cost=10, never discard failed cases')
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT / 'project'):
        parser.error('Choose a new output file inside project/')
    torch.set_num_threads(2)
    torch.manual_seed(20261011)
    data = LayoutDataset(ROOT / 'project/ml/initial_placement/data/transformer', 'validation')
    models = {}
    fingerprints = {}
    for version in args.versions:
        path = ROOT / 'project/ml/initial_placement/experiments/versions' / version / 'my_optimizer.py'
        spec = importlib.util.spec_from_file_location('benchmark_'+version, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        models[version] = module.MyOptimizer()
        fingerprints[version] = dict(source_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                                   for f in sorted(path.parent.glob('*.py'))},
                                     checkpoint_sha256=hashlib.sha256((path.parent/'checkpoints/model.pt').read_bytes()).hexdigest())
    counts = {n: 0 for n in args.scales}
    records = []
    for index, (shard_id, layout) in enumerate(data.indices):
        n = data.records[shard_id]['blocks']
        if n not in counts or counts[n] >= args.per_scale or layout < args.offset:
            continue
        shard = data.shards[shard_id]
        sample = data[index]
        if args.compatible_mib and sample['mib_conflicts']:
            continue
        counts[n] += 1
        block = shard[0][layout]
        valid = block[:, 0] > 0
        areas, flags = block[valid, 0], block[valid, 1:].clone()
        b2b, p2b, pins = [shard[j][layout] for j in (1, 2, 3)]
        target_tensor=shard[5][layout][valid][:,[2,3,0,1]].float()
        known=allowed_geometry(target_tensor,flags)
        if args.mib_policy=='area-cohorts':
            flags[:,2]=0
            groups={}
            for i in torch.nonzero(~(flags[:,:2]>0).any(-1)).flatten().tolist():
                groups.setdefault(float(areas[i]),[]).append(i)
            next_id=1
            for area,members in sorted(groups.items()):
                for start in range(0,len(members),8):
                    selected=members[start:start+8]
                    if len(selected)>1:flags[selected,2]=next_id;next_id+=1
        if args.mib_policy == 'compatible-partition':
            from project.ml.initial_placement.experiments.versions.v005_neural_physics.geometry import shared_shapes
            original=flags[:,2].clone()
            side=np.sqrt(areas.numpy())
            rectangles=np.column_stack((np.zeros((n,2)),side,side))
            adjusted,shape_index,shape_groups=shared_shapes(rectangles,areas.numpy(),flags.numpy(),known.numpy())
            flags[:,2]=0
            next_id=1
            for members in shape_groups:
                if len(members)>1 and original[int(members[0])]>0:
                    flags[members,2]=next_id;next_id+=1
            frozen={}
            for i in np.flatnonzero((shape_index<0)&(original.numpy()>0)):
                frozen.setdefault((int(original[i]),*adjusted[i,2:]),[]).append(int(i))
            for members in frozen.values():
                if len(members)>1:flags[members,2]=next_id;next_id+=1
        target = target_tensor.tolist()
        metrics = shard[6][layout].reshape(-1)
        baseline = dict(area_baseline=float(metrics[0]), hpwl_baseline=float(metrics[-2]+metrics[-1]))
        record = dict(blocks=n, shard_sha256=data.records[shard_id]['sha256'], layout_index=layout, results={})
        for name, model in models.items():
            if model.device.type == 'cuda':
                torch.cuda.synchronize(model.device)
            began = time.perf_counter()
            try:
                positions = model.solve(n, areas, b2b, p2b, pins, flags, known)
            except Exception as exc:
                if not args.keep_errors:raise
                if model.device.type=='cuda':torch.cuda.synchronize(model.device)
                seconds=time.perf_counter()-began
                record['results'][name]=dict(seconds=seconds,metrics=dict(is_feasible=False,cost=10.),
                                             diagnostics=dict(error=repr(exc)),positions=None)
                print(json.dumps(dict(blocks=n,sample=layout,version=name,seconds=seconds,cost=10.,feasible=False,error=repr(exc))),flush=True)
                continue
            if model.device.type == 'cuda':
                torch.cuda.synchronize(model.device)
            seconds = time.perf_counter()-began
            score = evaluate_solution(dict(positions=positions, runtime=1.), baseline,
                                      flags, b2b, p2b, pins, areas, target, median_runtime=1.)
            record['results'][name] = dict(seconds=seconds, metrics=asdict(score),
                                           diagnostics=dict(model.last_diagnostics), positions=positions)
            print(json.dumps(dict(blocks=n, sample=layout, version=name, seconds=seconds,
                                  cost=score.cost, feasible=score.is_feasible)), flush=True)
        records.append(record)
        if all(value >= args.per_scale for value in counts.values()):
            break
    assert all(value == args.per_scale for value in counts.values()), counts
    aggregate = {name: dict(cases=len(records), feasible=sum(r['results'][name]['metrics']['is_feasible'] for r in records),
                 weighted_cost=compute_total_score([r['results'][name]['metrics']['cost'] for r in records],
                                                   [r['blocks'] for r in records]),
                 solve_seconds=sum(r['results'][name]['seconds'] for r in records)) for name in models}
    report = dict(scope='Internal held-out data only; no gradients. mib_policy explicitly identifies original tasks or input-only compatible-MIB task variants. Not official public validation.',
                  arguments=vars(args) | {'output': str(args.output)}, fingerprints=fingerprints,
                  aggregate=aggregate, records=records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('AGGREGATE', json.dumps(aggregate), flush=True)


if __name__ == '__main__':
    main()

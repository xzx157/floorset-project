"""Re-score saved stages after the run. Only scalar evidence leaves the raw directory."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import contextlib
import io

from run import ROOT, PREV, HERE, COURSE, ENV, ENTRY, sha, write

os.environ.update(ENV)
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(COURSE / 'environments/a100-official-deps'), str(ROOT), str(ROOT / 'iccad2026contest')]
import torch
from iccad2026_evaluate import ContestEvaluator, evaluate_solution
from project.scripts import score_report
from project.model_test.timing_reference import score_scenarios


def read(path):
    return json.loads(path.read_text())


def output_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def get_scores(folder):
    for mod, filename in ((score_report, 'scores'), (score_scenarios, 'estimated_final')):
        if not (folder / filename).exists():
            sys.argv = ['score', '--summary', str(folder / 'run/summary.json'),
                        '--output', str(folder / filename)]
            with contextlib.redirect_stdout(io.StringIO()):
                mod.main()
    ref = read(folder / 'scores/score_breakdown.json')
    assert ref['nonnegative_cases'] == ref['feasible'] == 100
    with (folder / 'estimated_final/per_case.csv').open() as f:
        estimated = [row for row in csv.DictReader(f) if row['scenario'] == 'primary_final_estimate']
    with (folder / 'scores/per_case.csv').open() as f:
        actual = list(csv.DictReader(f))
    assert len(actual) == len(estimated) == 100
    for case, est in zip(actual, estimated):
        assert case['test_id'] == est['test_id']
        retain = ('test_id', 'blocks', 'local_cost', 'hpwl_gap', 'area_gap', 'boundary_violations',
                  'grouping_violations', 'mib_violations', 'quality_factor', 'violation_factor',
                  'solve_seconds', 'normalized_weight', 'alpha_reference_cost')
        yield {k: case[k] for k in retain} | dict(time_factor=est['time_factor'], estimate=est['cost'])


def profile(evaluator, folder, repeat, example):
    traces = [json.loads(line) for line in (folder / 'trace.jsonl').read_text().splitlines()][-100:]
    official = read(folder / 'run/summary.json')['cases']
    assert len(traces) == 100
    for i, sample in enumerate(traces):
        n = sample['n']
        assert n == i + 21 and min(sample['times'].values()) >= 0
        item = evaluator.dataset[i]
        area, b2b, p2b, pins, flags = item['input']
        base, targets = evaluator._extract_baseline(i, item['label'], b2b, p2b, pins, n)
        row = dict(repeat=repeat, test_id=i, blocks=n, **sample['times'], total=sample['total'],
                   constructor=sample['init'], triggered=int(bool(sample['q'])))
        row['geometry_s'] = row.pop('geometry')
        for key in ('rule', 'q'):
            data = sample[key]
            for name in ('actions', 'trials', 'accepted'):
                row[f'{key}_{name}'] = int(data.get(name, 0))
            row[f'{key}_kind'] = data.get('kind', '')
        for stage in ('legal', 'geometry', 'parent', 'ordered', 'final'):
            coords = sample[stage]
            assert len(coords) == n and all(min(p[:2]) >= 0 and min(p[2:]) > 0 for p in coords)
            metrics = evaluate_solution(dict(positions=coords, runtime=1.), base, flags,
                                        b2b, p2b, pins, area, targets, median_runtime=1.)
            assert metrics.is_feasible
            row[stage] = metrics.cost
            row[stage + '_b'] = metrics.boundary_violations
            row[stage + '_g'] = metrics.grouping_violations
            row[stage + '_m'] = metrics.mib_violations
        assert math.isclose(row['final'], official[i]['cost'], abs_tol=1e-9)
        if repeat == 1 and i == 57:
            write(example, dict(test_id=i, parent=sample['parent'], final=sample['final'],
                                groups=flags[:n, 3].tolist(), q=sample['q']))
        yield row


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    batch = HERE / 'runs' / sys.argv[1]
    out = batch / 'export'
    out.mkdir(exist_ok=True)
    audit = read(batch / 'completed.json')
    cfg = read(batch / 'config.json')
    hashes = cfg.pop('sha256')
    previous = read(PREV / 'a100/v160_20261216_matched/config.json')['sha256']
    shared = previous.keys() & hashes.keys()
    changed = sorted(name for name in shared if hashes[name] != previous[name])
    assert set(changed) <= {'project/scripts/update_file_inventory.py'}, changed
    assert len([name for name in shared if name.startswith('LiteTensorDataTest/')]) == 200
    audit.update(cfg, batch=batch.name, previous_common_hashes=len(shared), common_mismatches=changed,
                 earlier_manifest='v159_v160_a100/a100/v160_20261216_matched/config.json',
                 frozen={k:v for k,v in hashes.items() if k.endswith(('.npz', 'model.pt')) or
                         'v160_ecbl_room_q/' in k or '/report_' in k or k.endswith('iccad2026_evaluate.py')},
                 hash_manifest=sha(batch / 'config.json'), files={})
    audit['frozen'][str(Path(__file__).resolve().relative_to(ROOT))] = sha(Path(__file__))
    evaluator = ContestEvaluator(str(ROOT), verbose=False)
    evaluator._load_dataset()
    cases, probes = [], []
    for r in range(1, 4):
        for key in ENTRY:
            folder = batch / f'r{r}' / key
            run = folder / 'run'
            record = read(run / 'summary.json')
            assert record['comparison_key'] == audit['comparison_key'] and record['all_feasible']
            files = [run / s for s in ('summary.json', 'diagnostics.json', 'solutions.json', 'rescore.json')]
            if key == 'profile':
                probes.extend(profile(evaluator, folder, r, batch / 'example.json'))
                files.append(folder / 'trace.jsonl')
            else:
                cases.extend(dict(repeat=r, variant=key, **row) for row in get_scores(folder))
                files.extend([folder / 'scores/score_breakdown.json', folder / 'estimated_final/scenarios.json'])
            audit['files'].update({str(p.relative_to(batch)): sha(p) for p in files})
        print('Processed rotation', r, flush=True)
    assert len(cases) == 900 and len(probes) == 300
    output_csv(out / 'public.csv', cases)
    output_csv(out / 'paired.csv', probes)
    audit['export'] = {k:sha(out / k) for k in ('public.csv','paired.csv')}
    write(out / 'audit.json', audit)
    print('Export complete', flush=True)


if __name__ == '__main__':
    main()

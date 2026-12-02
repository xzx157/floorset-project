"""Run four frozen solvers sequentially through the original official runner."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
VARIANTS = {
    'final_v020': 'v020_refined_reference',
    'initial_v048': 'v048_exact_geometry',
    'initial_v049': 'v049_timed_contact_repair',
    'initial_v050': 'v050_ecbl_slot_search',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main():
    if Path(sys.prefix).resolve() != (ROOT/'project/.venv').resolve():
        raise SystemExit('Run using project/.venv/Scripts/python.exe or project/.venv/bin/python')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', help='Resume an interrupted batch without rerunning completed official solves')
    args = parser.parse_args()
    batch = args.resume or datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    batch_dir = HERE/'batches'/batch
    if batch_dir.resolve().parent != (HERE/'batches').resolve():
        raise ValueError('Invalid batch name')
    if not args.resume:
        batch_dir.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, FLOORSET_DEVICE='cpu', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    tracked = subprocess.check_output(['git', 'ls-files', '-z', '--', 'project'], cwd=ROOT).split(b'\0')
    paths = [ROOT/p.decode('utf-8') for p in tracked if p and p.endswith(b'.py')]
    paths += list(HERE.glob('*/my_optimizer.py'))+[Path(__file__).resolve()]
    paths += list((ROOT/'LiteTensorDataTest').glob('config_*/*.pth'))
    paths += [ROOT/'iccad2026contest/iccad2026_evaluate.py', ROOT/'project/docs/official/alpha_median_runtimes.csv',
              ROOT/'project/ml/initial_placement/experiments/versions/v020_refined_reference/checkpoints/model.pt']
    fingerprints = {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}
    metadata = dict(batch=batch, git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
                    platform=platform.platform(), python=sys.version, threads=2, device='cpu', seed=20261011,
                    cases=list(range(100)), variants=VARIANTS, sha256=fingerprints,
                    protocol='Independent full solve per variant, sequential CPU2; fixed source/weights/data; no gradients; initialization excluded by original official runner. All four results retained, no fastest rerun selection.')
    if args.resume:
        original = json.loads((batch_dir/'config.json').read_text(encoding='utf-8'))
        tool = Path(__file__).resolve().relative_to(ROOT).as_posix()
        assert all(sha(ROOT/name)==value for name,value in original['sha256'].items() if name!=tool)
        write(batch_dir/'resume.json', dict(original_config_sha256=sha(batch_dir/'config.json'),
              runner_sha256=sha(Path(__file__)), reason='Handle no-snapshot exports without config.json; reuse completed solve and score artifacts. No solver/data/weight changes.'))
        metadata = original
        fingerprints = original['sha256']
    else:
        write(batch_dir/'config.json', metadata)
    rows = []
    for key, version in VARIANTS.items():
        directory = HERE/key
        output = directory/'runs'/batch
        source = ROOT/'project/ml/initial_placement/experiments/versions'/version/'my_optimizer.py'
        command = [sys.executable, '-B', '-X', 'utf8', 'project/scripts/test_optimizer.py', '--optimizer', str(source),
                   '--all', '--threads', '2', '--seed', '20261011', '--require-feasible', '--no-snapshot',
                   '--export-dir', str(output), '--note', 'model_test matched CPU comparison '+batch]
        print('START', key, batch, flush=True)
        directory.joinpath('runs').mkdir(exist_ok=True)
        if output.joinpath('summary.json').exists():
            previous=json.loads(output.joinpath('summary.json').read_text(encoding='utf-8'))
            assert args.resume and previous['pipeline_passed'], 'Refuse to overwrite an existing run'
            status=0
            print('REUSE saved completed solve', key, flush=True)
        else:
            with (directory/'runs'/f'{batch}.log').open('w', encoding='utf-8') as log:
                status = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        if status:
            write(batch_dir/'failure.json', dict(variant=key, exit_code=status, log=str(directory/'runs'/f'{batch}.log')))
            raise SystemExit(f'{key} failed with exit {status}; preserve evidence and inspect logs')
        summary_path = output/'summary.json'
        scores = directory/'scores'/batch
        command = [sys.executable, '-B', '-X', 'utf8', 'project/scripts/score_report.py',
                   '--summary', str(summary_path), '--output', str(scores)]
        if not scores.exists():
            result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8')
            if result.returncode:
                raise RuntimeError(result.stderr)
        report = json.loads((scores/'score_breakdown.json').read_text(encoding='utf-8'))
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        assert report['feasible']==report['nonnegative_cases']==100
        assert all(c['rescore_consistent'] for c in summary['cases'])
        shutil.copyfile(scores/'score_breakdown.json', directory/'score_breakdown.json')
        shutil.copyfile(scores/'per_case.csv', directory/'per_case.csv')
        # Publish small original evidence while full coordinates/logs remain local.
        for name in ('summary.json', 'diagnostics.json'):
            shutil.copyfile(output/name, directory/name)
        write(directory/'evaluation_config.json', dict(batch=batch, original_entrypoint=source.relative_to(ROOT).as_posix(),
            command=summary['command'], shared_batch_config=(batch_dir/'config.json').relative_to(ROOT).as_posix(),
            export_scope='Original --no-snapshot output has no config.json; this metadata is assembled by the comparison driver.'))
        rows.append(dict(variant=key, version=version, official_local_score=report['official_local_score'],
                         alpha_reference_score=report['alpha_reference_score'], feasible=report['feasible'],
                         solve_seconds=report['solve_time']['total'], median_seconds=report['solve_time']['median'],
                         p95_seconds=report['solve_time']['p95'], maximum_seconds=report['solve_time']['maximum'],
                         floor_cases=report['time_factor_floor_cases'], weighted_terms=report['weighted_terms'],
                         violation_totals=report['violation_totals'], summary_sha256=sha(summary_path),
                         score_sha256=sha(scores/'score_breakdown.json')))
        write(batch_dir/'partial.json', rows)
        print('DONE', json.dumps(rows[-1], ensure_ascii=False), flush=True)
    tool = Path(__file__).resolve().relative_to(ROOT).as_posix()
    assert all(sha(ROOT/name)==value for name,value in fingerprints.items() if args.resume is None or name!=tool), 'Source/data/weights changed during comparison'
    write(batch_dir/'summary.json', dict(batch=batch, results=rows))
    write(HERE/'comparison.json', dict(batch=batch, protocol=metadata['protocol'], results=rows))
    with (HERE/'comparison.csv').open('w', newline='', encoding='utf-8') as f:
        fields=[k for k,v in rows[0].items() if not isinstance(v,dict)]
        writer=csv.DictWriter(f, fieldnames=fields, extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    print('COMPLETE', batch, flush=True)


if __name__=='__main__':
    main()

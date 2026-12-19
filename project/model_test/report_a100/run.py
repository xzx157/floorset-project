"""Three full rotations on one A100 plus separate diagnostic runs. Run from repo root."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
COURSE = ROOT.parent
VERSIONS = ROOT / 'project/ml/initial_placement/experiments/versions'
PREV = ROOT / 'project/model_test/v159_v160_a100'
PLAN = json.loads((PREV / 'PLAN.json').read_text())
GPU = PLAN['gpu_uuid']
ENTRY = {'v160': 'v160_ecbl_room_q', 'laplacian': 'report_laplacian',
         'rule': 'report_rule', 'profile': 'report_profile'}
ORDERS = [('v160', 'laplacian', 'rule'), ('laplacian', 'rule', 'v160'),
          ('rule', 'v160', 'laplacian')]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU, FLOORSET_DEVICE='cuda:0',
           FLOORSET_CLARABEL011_PATH=str(COURSE / 'environments/clarabel-011/clarabel'),
           PYTHONPATH=str(COURSE / 'environments/a100-official-deps'), PYTHONUNBUFFERED='1',
           OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
           NUMEXPR_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(COURSE / 'tmp'),
           XDG_CACHE_HOME=str(COURSE / 'cache'), CUDA_CACHE_PATH=str(COURSE / 'cache/cuda'),
           TORCH_HOME=str(COURSE / 'cache/torch'), NUMBA_CACHE_DIR=str(COURSE / 'cache/numba'),
           MPLCONFIGDIR=str(COURSE / 'cache/matplotlib'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def freeze():
    files = list((ROOT / 'LiteTensorDataTest').glob('config_*/*.pth'))
    assert len(files) == 200
    files += [ROOT / 'iccad2026contest/iccad2026_evaluate.py', Path(__file__).resolve(),
              ROOT / 'project/docs/official/alpha_median_runtimes.csv', PREV / 'PLAN.json']
    for directory in (VERSIONS, ROOT / 'project/ml/layout_refinement/experiments/versions'):
        for pattern in ('*/*.py', '*/CONFIG.json', '*/CHECKPOINTS.json'):
            files.extend(directory.glob(pattern))
    for folder in ('project/scripts', 'project/ml/layout_refinement', 'project/model_test/timing_reference'):
        files.extend((ROOT / folder).glob('*.py'))
    for asset in PLAN['assets'].values():
        files.append(ROOT / asset['path'])
        assert sha(files[-1]) == asset['sha256']
    assert sha(VERSIONS / ENTRY['v160'] / 'my_optimizer.py') == (
        '92e7a0120e1828effcd9f05bbce33f00343ff78a4072f2f924c5bc3922b4a37a')
    backend = json.loads((ROOT / 'project/model_test/target35/BACKEND_ENV_VALIDATED.json').read_text())
    for path, digest in backend['files'].items():
        assert sha(Path(path)) == digest
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}


def sample():
    out = subprocess.check_output(['nvidia-smi', '-i', GPU, '--query-compute-apps=pid',
                                   '--format=csv,noheader,nounits'], text=True, timeout=10)
    foreign = []
    for pid in map(int, out.split()):
        try:
            if os.getpgid(pid) != os.getpgrp():
                foreign.append(pid)
        except ProcessLookupError:
            pass
    return dict(timestamp=time.time(), load=os.getloadavg(), apps=len(out.split()), foreign=foreign)


def observe(stop, rows):
    while not stop.is_set():
        try:
            rows.append(sample())
        except Exception as exc:
            rows.append(dict(error=repr(exc)))
        stop.wait(2)


def run(folder, key, smoke=False):
    folder.mkdir(parents=True, exist_ok=False)
    entry = VERSIONS / ENTRY[key] / 'my_optimizer.py'
    cmd = [sys.executable, '-B', 'project/scripts/test_optimizer.py', '--optimizer', str(entry)]
    cmd += ['--case-ids', '0', '49', '99'] if smoke else ['--all']
    cmd += ['--threads', '2', '--seed', '20261011', '--require-feasible',
            '--no-snapshot', '--export-dir', str(folder / 'run')]
    env = dict(ENV)
    if key == 'profile':
        env['FLOORSET_TRACE'] = str(folder / 'trace.jsonl')
    print('START', folder.relative_to(HERE), time.ctime(), flush=True)
    with (folder / 'run.log').open('w') as log:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    report = json.loads((folder / 'run/summary.json').read_text())
    cases = report['cases']
    assert [c['test_id'] for c in cases] == ([0, 49, 99] if smoke else list(range(100)))
    assert all(c['is_feasible'] and c['rescore_consistent'] for c in cases)
    solutions = json.loads((folder / 'run/solutions.json').read_text())['solutions']
    assert all(min(p[:2]) >= 0 for c in solutions for p in c['positions'])
    if key == 'profile':
        logs = [json.loads(line) for line in (folder / 'trace.jsonl').read_text().splitlines()]
        assert [x['final'] for x in logs[-len(cases):]] == [c['positions'] for c in solutions]
    print('DONE', key, sum(c['runtime_seconds'] for c in cases), time.ctime(), flush=True)
    return report['comparison_key']


def main():
    os.umask(0o077)
    batch = HERE / 'runs' / sys.argv[1]
    assert batch.parent == HERE / 'runs' and batch.name not in ('.', '..')
    assert not sample()['foreign']
    batch.mkdir(parents=True, exist_ok=False)
    stamps = freeze()
    code = """import torch, json, sys, importlib.metadata as m
assert torch.cuda.device_count() == 1 and 'A100' in torch.cuda.get_device_name(0)
print(json.dumps(dict(device=torch.cuda.get_device_name(0),python=sys.version,
    packages={p:m.version(p) for p in ('torch','numpy','scipy','numba','matplotlib','shapely','requests','tqdm')})))"""
    config = json.loads(subprocess.check_output([sys.executable, '-B', '-c', code], env=ENV))
    write(batch / 'config.json', dict(config, gpu=GPU, threads=2, seed=20261011, entry=ENTRY,
          orders=ORDERS, sha256=stamps, commit=subprocess.check_output(
              ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()))
    stop, rows = threading.Event(), []
    observer = threading.Thread(target=observe, args=(stop, rows), daemon=True)
    observer.start()
    try:
        for key in ('profile', 'laplacian', 'rule', 'v160'):
            run(batch / 'smoke' / key, key, True)
        keys = set()
        for r, order in enumerate(ORDERS, 1):
            for key in (*order, 'profile'):
                assert not any(x.get('foreign') for x in rows)
                keys.add(run(batch / f'r{r}' / key, key))
        assert len(keys) == 1 and freeze() == stamps
    finally:
        stop.set()
        observer.join()
        write(batch / 'monitor.json', rows)
    assert not any(x.get('error') or x.get('foreign') for x in rows)
    write(batch / 'completed.json', dict(comparison_key=keys.pop(), samples=len(rows),
          gpu_samples=sum(bool(x['apps']) for x in rows), foreign=0, errors=0, hashes_rechecked=True))
    print('COMPLETE', batch.name, time.ctime(), flush=True)


if __name__ == '__main__':
    main()

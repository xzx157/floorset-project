"""Measure fresh-process setup separately from official solve timing; no data read."""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/'iccad2026contest')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path)
    p.add_argument('--worker')
    p.add_argument('--phase',choices=['v159','v160'],default='v159')
    a = p.parse_args()
    if a.worker:
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        assert torch.cuda.device_count() == 1 and 'A100' in torch.cuda.get_device_name(0)
        module = importlib.import_module('project.ml.initial_placement.experiments.versions.' + a.worker + '.my_optimizer')
        started = time.perf_counter()
        solver = module.MyOptimizer()
        torch.cuda.synchronize()
        print(json.dumps(dict(version=a.worker, constructor_seconds=time.perf_counter()-started,
                              reported_initialization_seconds=solver.initialization_seconds,
                              peak_allocated_bytes=torch.cuda.max_memory_allocated())), flush=True)
        return
    assert a.output and not a.output.exists() and a.output.resolve().is_relative_to(ROOT/'project')
    plan = json.loads((Path(__file__).parent/'PLAN.json').read_text(encoding='utf-8'))
    versions = list(plan['phases'][a.phase].values())
    rows = []
    for rd in range(3):
        for version in versions[rd:] + versions[:rd]:
            started = time.perf_counter()
            r = subprocess.run([sys.executable, '-B', __file__, '--worker', version], cwd=ROOT,
                               capture_output=True, text=True, check=True)
            row = json.loads(r.stdout.strip().splitlines()[-1])
            row.update(round=rd+1, process_seconds=time.perf_counter()-started, stderr=r.stderr)
            rows.append(row)
            print(json.dumps({k:v for k,v in row.items() if k!='stderr'}), flush=True)
    a.output.write_text(json.dumps(dict(scope='Fresh process constructor and process wall time; OS cache not cleared; no solve or data access', rows=rows), indent=2)+'\n')


if __name__ == '__main__':
    main()

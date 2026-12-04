"""Separate first cache population from later fresh-process initialization."""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'iccad2026contest')]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version',default='v154_cached_kernels');p.add_argument('--output',type=Path);p.add_argument('--worker',action='store_true')
    a=p.parse_args()
    if a.worker:
        import torch
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        module=importlib.import_module('project.ml.initial_placement.experiments.versions.'+a.version+'.my_optimizer')
        began=time.perf_counter();solver=module.MyOptimizer();torch.cuda.synchronize()
        elapsed=time.perf_counter()-began
        from project.ml.initial_placement.experiments.versions.v154_cached_kernels.cache import MODULES
        from numba.core.registry import CPUDispatcher
        stats={}
        for name in MODULES:
            m=importlib.import_module('project.ml.initial_placement.experiments.versions.'+name)
            for key,value in vars(m).items():
                if isinstance(value,CPUDispatcher) and value.py_func.__module__==m.__name__:
                    stats[name+'.'+key]=dict(hits=sum(value.stats.cache_hits.values()),misses=sum(value.stats.cache_misses.values()))
        print(json.dumps(dict(constructor_seconds=elapsed,cache_stats=stats,peak_allocated_bytes=torch.cuda.max_memory_allocated())),flush=True)
        return
    assert a.output and not a.output.exists() and a.output.resolve().is_relative_to(ROOT/'project')
    rows=[]
    for trial in range(3):
        began=time.perf_counter()
        r=subprocess.run([sys.executable,'-B',__file__,'--worker','--version',a.version],cwd=ROOT,text=True,capture_output=True,check=True)
        row=json.loads(r.stdout.strip().splitlines()[-1]);row.update(trial=trial+1,process_seconds=time.perf_counter()-began,stderr=r.stderr)
        rows.append(row);print(json.dumps({k:v for k,v in row.items() if k!='stderr'}),flush=True)
    a.output.write_text(json.dumps(dict(version=a.version,scope='No layouts or data; first trial may populate native cache; later trials fresh processes reusing disk cache, not clean-install measurements',cache_dir=os.environ.get('NUMBA_CACHE_DIR'),rows=rows),indent=2)+'\n')

if __name__=='__main__':main()

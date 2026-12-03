"""Same-prediction differential replay of fixed-work legalization, not solve timing."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import FunctionType,MethodType
ROOT=Path(__file__).resolve().parents[6]
sys.path.insert(0,str(ROOT/'iccad2026contest'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    assert out.is_relative_to(ROOT/'project') and not out.exists()
    import numpy as np
    import torch
    from .my_optimizer import MyOptimizer
    from ..v020_refined_reference.legalize import legalize as original
    from project.ml.layout_refinement.experiments.versions.v053_topology_a_ranker.collection import selected_cases,build_case
    from project.ml.layout_refinement.experiments.versions.v048_operator_q.cases import DATA_ROOT,SCALES
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    data,selected=selected_cases(DATA_ROOT,'validation',SCALES,3,2026120305)
    solver=MyOptimizer();function=solver.legalizer.solve.__wrapped__
    accelerated=function.__globals__['legalize'];rows=[]
    current={}
    def replay(*args):
        started=time.perf_counter();a,ad=original(*args);original_seconds=time.perf_counter()-started
        started=time.perf_counter();b,bd=accelerated(*args);fast_seconds=time.perf_counter()-started
        same=np.array_equal(a,b)
        rows.append(dict(**current,same_layout=same,original_seconds=original_seconds,fast_seconds=fast_seconds,
            max_coordinate_difference=float(np.max(abs(np.asarray(a)-np.asarray(b))))))
        if not same:raise RuntimeError('Fixed-work legalizer changed coordinates: '+str(current))
        return b,bd
    replacement=FunctionType(function.__code__,dict(function.__globals__,legalize=replay),function.__name__,function.__defaults__,function.__closure__)
    solver.legalizer.solve=MethodType(torch.inference_mode()(replacement),solver.legalizer)
    for shard,index in selected:
        case,args=build_case(data,shard,index)
        current.update(group=case.group,blocks=case.problem.block_count)
        solver.legalizer.solve(*args)
        print(case.problem.block_count,rows[-1]['same_layout'],flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(split='internal_validation',seed=2026120305,
        split_audit_sha256=data.split_audit_sha256,scope='Identical predictions and legalizer arguments; not full solve timing',rows=rows),indent=2)+'\n')

if __name__=='__main__':main()

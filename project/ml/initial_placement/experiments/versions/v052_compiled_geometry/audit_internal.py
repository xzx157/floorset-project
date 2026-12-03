"""Alternating paired complete solves; targets are used only by the external audit."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[6]
sys.path.insert(0,str(ROOT/'iccad2026contest'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--versions',nargs='+',default=['v050_ecbl_slot_search','v052_compiled_geometry'])
    p.add_argument('--per-scale',type=int,default=2)
    p.add_argument('--seed',type=int,default=2026120303)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    assert not out.exists() and out.is_relative_to(ROOT/'project')
    import numpy as np
    import torch
    from project.ml.layout_refinement.experiments.versions.v053_topology_a_ranker.collection import selected_cases,build_case
    from project.ml.layout_refinement.experiments.versions.v048_operator_q.cases import DATA_ROOT,SCALES
    from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import official_metrics
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    data,selected=selected_cases(DATA_ROOT,'validation',SCALES,a.per_scale,a.seed)
    solvers={v:importlib.import_module('project.ml.initial_placement.experiments.versions.'+v+'.my_optimizer').MyOptimizer() for v in a.versions}
    rows=[]
    for position,(shard,index) in enumerate(selected):
        case,args=build_case(data,shard,index)
        order=a.versions if position%2==0 else list(reversed(a.versions))
        results={}
        for version in order:
            solver=solvers[version]
            torch.cuda.synchronize();started=time.perf_counter()
            layout=solver.solve(*args)
            torch.cuda.synchronize();seconds=time.perf_counter()-started
            metrics=official_metrics(case,layout)
            assert metrics.is_feasible
            results[version]=dict(seconds=seconds,cost=metrics.cost,layout=layout,diagnostics=solver.last_diagnostics)
        rows.append(dict(group=case.group,blocks=case.problem.block_count,results=results))
        print(case.problem.block_count,' '.join(f'{v}: {results[v]["seconds"]:.4f}s {results[v]["cost"]:.9f}' for v in a.versions),flush=True)
    w=np.exp((np.array([r['blocks'] for r in rows])-120)/12)
    base=a.versions[0]
    summary={v:dict(seconds=sum(r['results'][v]['seconds'] for r in rows),
        cost=float(np.average([r['results'][v]['cost'] for r in rows],weights=w)),
        worse_cases=sum(r['results'][v]['cost']>r['results'][base]['cost']+1e-9 for r in rows),
        same_layouts=sum(np.array_equal(r['results'][v]['layout'],r['results'][base]['layout']) for r in rows)) for v in a.versions}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(seed=a.seed,split='internal_validation',split_audit_sha256=data.split_audit_sha256,
        versions=a.versions,rows=rows,summary=summary),indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()

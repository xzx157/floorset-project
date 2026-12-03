"""Replay a fixed two-sweep terminal step on internal layouts only."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[6]
sys.path.insert(0,str(ROOT/'iccad2026contest'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();assert out.is_relative_to(ROOT/'project') and not out.exists()
    import numpy as np
    import torch
    from ..v048_exact_geometry.sweep import sweep,warmup
    from ..v020_refined_reference.kernels import LayoutQuality
    from ..v020_refined_reference.polish import primitives
    from project.ml.layout_refinement.experiments.versions.v053_topology_a_ranker.collection import selected_cases,build_case
    from project.ml.layout_refinement.experiments.versions.v048_operator_q.cases import DATA_ROOT,SCALES
    from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import official_metrics
    torch.set_num_threads(2);torch.set_num_interop_threads(1);warmup()
    data,selected=selected_cases(DATA_ROOT,'validation',SCALES,3,2026120305)
    source=Path(__file__).parent.parent/'v055_preserved_refinement/runs/paired_internal.json'
    old={r['group']:r for r in json.loads(source.read_text())['rows']}
    rows=[]
    for shard,index in selected:
        case,_=build_case(data,shard,index);problem=case.problem
        r=np.asarray(old[case.group]['results']['v055_preserved_refinement']['layout'],dtype=np.float64)
        q=LayoutQuality(problem.area_targets,problem.constraints,problem.b2b_connectivity,problem.p2b_connectivity,problem.pins_pos)
        before=official_metrics(case,r)
        started=time.perf_counter();changed=0;values=primitives(r,q)
        for _ in range(2):
            candidate=sweep(problem,r,q);new=primitives(candidate,q)
            if all(x<=y for x,y in zip(new,values)) and any(x<y for x,y in zip(new,values)):
                r,values=candidate,new;changed+=1
            else:break
        seconds=time.perf_counter()-started
        after=official_metrics(case,r)
        assert after.is_feasible and after.cost<=before.cost+1e-12
        rows.append(dict(group=case.group,blocks=problem.block_count,before=before.cost,after=after.cost,seconds=seconds,changed=changed))
    w=np.exp((np.array([r['blocks'] for r in rows])-120)/12)
    report=dict(source=str(source.relative_to(ROOT)),rows=rows,summary=dict(before=float(np.average([r['before'] for r in rows],weights=w)),after=float(np.average([r['after'] for r in rows],weights=w)),seconds=sum(r['seconds'] for r in rows),improved=sum(r['after']<r['before']-1e-9 for r in rows)))
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['summary']),flush=True)

if __name__=='__main__':main()

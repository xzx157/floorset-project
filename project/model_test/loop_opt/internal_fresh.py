"""Rotate candidate order on audited internal data; never an official public score."""
import argparse
import csv
import importlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'iccad2026contest')]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--versions',nargs='+',required=True)
    p.add_argument('--per-scale',type=int,default=2)
    p.add_argument('--seed',type=int,default=2026120310)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--exclude-reports',nargs='+',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    assert out.is_relative_to(ROOT/'project') and not out.exists()
    import numpy as np
    import torch
    from project.ml.layout_refinement.experiments.versions.v053_topology_a_ranker.collection import selected_cases,build_case
    from project.ml.layout_refinement.experiments.versions.v048_operator_q.cases import DATA_ROOT,SCALES
    from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import official_metrics
    from iccad2026_evaluate import compute_cost,compute_total_score
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    medians={int(r['test_id'])+21:float(r['median_runtime_s'])*(.26102306306451606) for r in csv.DictReader((ROOT/'project/docs/official/alpha_median_runtimes.csv').open())}
    data,proposals=selected_cases(DATA_ROOT,'validation',SCALES,a.per_scale+5,a.seed)
    excluded=set()
    for path in a.exclude_reports:
        excluded.update(row['group'] for row in json.loads(path.read_text())['rows'])
    selected=[];counts={n:0 for n in SCALES}
    for shard,index in proposals:
        record=data.records[shard];group=record['sha256'][:16]+':'+str(index);n=record['blocks']
        if group not in excluded and counts[n]<a.per_scale:
            selected.append((shard,index));counts[n]+=1
    assert all(n==a.per_scale for n in counts.values()),counts
    solvers={v:importlib.import_module('project.ml.initial_placement.experiments.versions.'+v+'.my_optimizer').MyOptimizer() for v in a.versions}
    rows=[]
    for k,(shard,index) in enumerate(selected):
        case,args=build_case(data,shard,index);results={}
        offset=k%len(a.versions);order=a.versions[offset:]+a.versions[:offset]
        for version in order:
            solver=solvers[version];torch.cuda.synchronize();started=time.perf_counter()
            layout=solver.solve(*args);torch.cuda.synchronize();seconds=time.perf_counter()-started
            metrics=official_metrics(case,layout)
            assert metrics.is_feasible and all(rect[0]>=0 and rect[1]>=0 for rect in layout)
            cost=compute_cost(metrics.hpwl_gap,metrics.area_gap,metrics.violations_relative,seconds/medians[case.problem.block_count],True)
            results[version]=dict(seconds=seconds,local=metrics.cost,timed_proxy=cost,layout=layout,diagnostics=solver.last_diagnostics)
        rows.append(dict(group=case.group,blocks=case.problem.block_count,results=results))
        print(case.problem.block_count,' '.join(f"{v.split('_')[0]} {results[v]['seconds']:.3f}s/{results[v]['local']:.6f}" for v in a.versions),flush=True)
    blocks=[r['blocks'] for r in rows]
    summary={v:dict(seconds=sum(r['results'][v]['seconds'] for r in rows),
        local=compute_total_score([r['results'][v]['local'] for r in rows],blocks),
        timed_proxy=compute_total_score([r['results'][v]['timed_proxy'] for r in rows],blocks)) for v in a.versions}
    base=summary[a.versions[0]]
    for v in summary:
        summary[v]['layout_ratio']=summary[v]['local']/base['local']
        summary[v]['eligible']=summary[v]['layout_ratio']<=1.05 and summary[v]['timed_proxy']<base['timed_proxy']
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(seed=a.seed,split='internal_validation',
        split_audit_sha256=data.split_audit_sha256,source='Internal target metrics, size-conditioned Alpha time proxy; NOT official public scores',
        versions=a.versions,excluded_previous_groups=len(excluded),summary=summary,rows=rows),indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()

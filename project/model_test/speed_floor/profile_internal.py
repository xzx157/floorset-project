"""Profile full solves on replayed INTERNAL development groups, never public data."""
import argparse
import cProfile
import importlib
import json
from pathlib import Path
import pstats
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/'iccad2026contest')]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version', default='v124_projection_full_qp')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    out = a.output.resolve()
    assert out.is_relative_to(ROOT/'project') and not out.exists()
    import torch
    from project.ml.initial_placement.transformer_dataset import LayoutDataset
    from project.ml.layout_refinement.experiments.versions.v048_operator_q.cases import DATA_ROOT
    from project.ml.layout_refinement.experiments.versions.v053_topology_a_ranker.collection import build_case
    from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import official_metrics
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    source = ROOT/'project/model_test/target35/runs/independent72.json'
    previous = json.loads(source.read_text())
    groups = {}; seen = set()
    for row in previous['rows']:
        if row['blocks'] not in seen:
            groups[row['group']] = row['blocks']; seen.add(row['blocks'])
    data = LayoutDataset(DATA_ROOT, 'validation', preload=False)
    selected = [(s,i) for s,i in data.indices if data.records[s]['sha256'][:16]+':'+str(i) in groups]
    assert len(selected) == len(groups) == 12
    solver = importlib.import_module('project.ml.initial_placement.experiments.versions.'+a.version+'.my_optimizer').MyOptimizer()
    profile = cProfile.Profile(); rows = []
    for shard,index in selected:
        case,args = build_case(data,shard,index)
        torch.cuda.synchronize(); began=time.perf_counter(); profile.enable()
        layout=solver.solve(*args)
        profile.disable();torch.cuda.synchronize();seconds=time.perf_counter()-began
        metrics=official_metrics(case,layout);assert metrics.is_feasible
        rows.append(dict(group=case.group,blocks=case.problem.block_count,seconds=seconds,local=metrics.cost,diagnostics=solver.last_diagnostics))
    stats=pstats.Stats(profile)
    rank=sorted(stats.stats.items(),key=lambda x:x[1][3],reverse=True)[:200]
    result=dict(version=a.version,scope='Internal development replay12; cProfile overhead; NOT formal runtime',rows=rows,
                rank=[dict(file=k[0],line=k[1],function=k[2],calls=v[1],self=v[2],cumulative=v[3]) for k,v in rank])
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['rank'][:45],indent=2))

if __name__=='__main__': main()

"""Profile full solves on audited internal cases, never the official public set."""
import cProfile,json,pstats,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'iccad2026contest')]
import torch
from project.ml.layout_refinement.experiments.versions.v053_topology_a_ranker.collection import selected_cases,build_case
from project.ml.layout_refinement.experiments.versions.v048_operator_q.cases import DATA_ROOT,SCALES
from project.ml.initial_placement.experiments.versions.v073_official_short.my_optimizer import MyOptimizer

def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    data,proposals=selected_cases(DATA_ROOT,'validation',SCALES,10,2026120435)
    excluded=set()
    for p in (ROOT/'project/model_test/loop_opt/runs').glob('*.json'):
        d=json.loads(p.read_text())
        if 'versions' in d:excluded.update(r['group'] for r in d['rows'])
    chosen=[];seen=set()
    for shard,index in proposals:
        rec=data.records[shard];group=rec['sha256'][:16]+':'+str(index)
        if group not in excluded and rec['blocks'] not in seen:chosen.append((shard,index));seen.add(rec['blocks'])
    assert len(chosen)==12
    solver=MyOptimizer();profile=cProfile.Profile();rows=[]
    for shard,index in chosen:
        case,args=build_case(data,shard,index);torch.cuda.synchronize();started=time.perf_counter();profile.enable();layout=solver.solve(*args);profile.disable();torch.cuda.synchronize()
        rows.append(dict(group=case.group,blocks=case.problem.block_count,seconds=time.perf_counter()-started,diagnostics=solver.last_diagnostics))
    stats=pstats.Stats(profile);rank=sorted(stats.stats.items(),key=lambda x:x[1][3],reverse=True)[:100]
    out=ROOT/'project/model_test/target35/runs/profile.json';assert not out.exists();out.parent.mkdir(exist_ok=True)
    result=dict(scope='Audited internal12 full solves; profiling overhead applies',rows=rows,rank=[dict(file=k[0],line=k[1],function=k[2],calls=v[1],self=v[2],cumulative=v[3]) for k,v in rank])
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['rank'][:35],indent=2))
if __name__=='__main__':main()

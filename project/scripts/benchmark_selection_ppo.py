"""Live equal-work raw/warm/PPO layout search; all final layouts rescored."""
import argparse
import json
from pathlib import Path
import numpy as np
from project.scripts.benchmark_work_control import ROOT,V,load
from project.scripts.experiment_store import sha256
from project.ml.layout_refinement.geometry import ProblemInput,check_layout
from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.validate import selected_cases
from project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from project.ml.layout_refinement.experiments.versions.v017_selection_ppo.policy import Policy
from project.ml.layout_refinement.experiments.versions.v017_selection_ppo.search import solve


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--checkpoints',type=Path,required=True)
    p.add_argument('--per-scale',type=int,default=1)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1])
    p.add_argument('--sample-seed',type=int,default=2026112403)
    p.add_argument('--timed',action='store_true')
    a=p.parse_args()
    if a.output_dir.exists():p.error('choose a new directory')
    cases=LazyGroupFlowCases(ROOT/'project/ml/initial_placement/data/transformer','validation')
    from iccad2026_evaluate import evaluate_solution,compute_total_score
    guide=load();train=json.loads((a.checkpoints/'report.json').read_text())
    warm=Policy.load(a.checkpoints/(train['best_warm']['name']+'.npz'));model=Policy.load(a.checkpoints/'selected.npz')
    a.output_dir.mkdir(parents=True)
    config=dict(source=cases.source,per_scale=a.per_scale,seeds=a.seeds,sample_seed=a.sample_seed,fixed=not a.timed,
        selected_sha256=sha256(a.checkpoints/'selected.npz'),warm_sha256=sha256(a.checkpoints/(train['best_warm']['name']+'.npz')),
        source_sha256={str(f.relative_to(ROOT)):sha256(f) for f in [Path(__file__),*sorted((V/'v017_selection_ppo').glob('*.py'))]})
    (a.output_dir/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8');rows=[]
    for case,(shard,index) in enumerate(selected_cases(cases.data,a.per_scale,a.sample_seed)):
        inputs,reference=cases.solve_inputs(shard,index);problem=ProblemInput.from_solve(*inputs);initial=cases.initial(inputs)
        m=cases.data.shards[shard][6][index].reshape(-1);baseline=dict(area_baseline=float(m[0]),hpwl_baseline=float(m[-2]+m[-1]))
        for seed in a.seeds:
            methods=['raw','warm','ppo'];offset=len(rows)%3;methods=methods[offset:]+methods[:offset];results={}
            for method in methods:
                policy=warm if method=='warm' else model
                layout,r=solve(problem,initial,guide.reference_model,guide.geometry_config,guide.annealing,policy,
                    method='raw' if method=='raw' else 'ppo',seed=seed,fixed=not a.timed)
                score=evaluate_solution(dict(positions=layout.tolist(),runtime=1.),baseline,inputs[5],inputs[2],inputs[3],inputs[4],inputs[1],reference,median_runtime=1.)
                r.update(official_cost=score.cost,feasible=bool(score.is_feasible and check_layout(problem,layout).is_feasible))
                results[method]=r
                with (a.output_dir/'layouts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(case=case,seed=seed,method=method,layout=layout.tolist()))+'\n')
            row=dict(case=case,blocks=problem.block_count,index=index,seed=seed,results=results);rows.append(row)
            with (a.output_dir/'records.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            print(json.dumps(dict(case=case,blocks=problem.block_count,seed=seed,
                costs={k:r['official_cost'] for k,r in results.items()},lp={k:r['lp_calls'] for k,r in results.items()},
                complete={k:r['fixed_complete'] for k,r in results.items()})),flush=True)
    aggregate={}
    for method in ('raw','warm','ppo'):
        rs=[r['results'][method] for r in rows]
        aggregate[method]=dict(cost=compute_total_score([r['official_cost'] for r in rs],[r['blocks'] for r in rows]),
            runs=len(rs),feasible=sum(r['feasible'] for r in rs),lp_calls=sum(r['lp_calls'] for r in rs),
            fixed_complete=sum(r['fixed_complete'] for r in rs),seconds=sum(r['seconds'] for r in rs),size_trials=sum(r['size_trials'] for r in rs))
    (a.output_dir/'summary.json').write_text(json.dumps(dict(**config,aggregate=aggregate,records=rows),indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(aggregate),flush=True)


if __name__=='__main__':main()

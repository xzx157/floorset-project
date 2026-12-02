"""Correct the missing v032 versus v017 same-input, equal-work comparison."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
from project.scripts.benchmark_work_control import ROOT,V,load
from project.scripts.experiment_store import sha256
from project.scripts.analyze_work_control import compare
from project.ml.layout_refinement.geometry import ProblemInput,check_layout
from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.validate import selected_cases
from project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from project.ml.layout_refinement.experiments.versions.v015_deferred_quality.search import GuidedTopologyRefiner,GuidedSearchBudget
from project.ml.layout_refinement.experiments.versions.v017_selection_ppo.policy import Policy
from project.ml.layout_refinement.experiments.versions.v017_selection_ppo.search import solve


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--per-scale',type=int,default=1)
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1])
    p.add_argument('--sample-seed',type=int,default=2026112404)
    a=p.parse_args()
    if a.output_dir.exists() or not a.output_dir.resolve().is_relative_to(ROOT/'project'):p.error('choose a new project directory')
    cases=LazyGroupFlowCases(ROOT/'project/ml/initial_placement/data/transformer','validation')
    from iccad2026_evaluate import evaluate_solution,compute_total_score
    previous=GuidedTopologyRefiner.from_checkpoints(V/'v010_soft_observation/checkpoints/soft_observation_smoke_20261123.npz',
        V/'v013_calibrated_quality/checkpoints/references_20261123.npz',V/'v014_bounded_quality/checkpoints/post_sizing_forest_20261123.npz')
    guide=load();new_path=V/'v017_selection_ppo/checkpoints/retrain_20261124/selected.npz';policy=Policy.load(new_path)
    config=dict(source=cases.source,sample_seed=a.sample_seed,per_scale=a.per_scale,seeds=a.seeds,
        fixed_budget=asdict(GuidedSearchBudget(max_seconds=300.)),shared_initial=True,runtime_factor=1.,
        experiment='whole-version comparison, not an isolated actor ablation',
        source_sha256=sha256(Path(__file__)),v017_sha256=sha256(new_path))
    a.output_dir.mkdir(parents=True)
    (a.output_dir/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8');rows=[]
    import hashlib
    for case,(shard,index) in enumerate(selected_cases(cases.data,a.per_scale,a.sample_seed)):
        inputs,reference=cases.solve_inputs(shard,index);problem=ProblemInput.from_solve(*inputs);initial=cases.initial(inputs)
        initial_hash=hashlib.sha256(np.asarray(initial.layout,dtype=float).tobytes()).hexdigest()
        m=cases.data.shards[shard][6][index].reshape(-1);baseline=dict(area_baseline=float(m[0]),hpwl_baseline=float(m[-2]+m[-1]))
        with (a.output_dir/'initials.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(case=case,initial=np.asarray(initial.layout).tolist()))+'\n')
        for seed in a.seeds:
            methods=['v032','v017'] if len(rows)%2==0 else ['v017','v032'];results={}
            for method in methods:
                start=time.perf_counter();cpu=time.process_time()
                if method=='v032':
                    r=previous.refine(problem,initial,GuidedSearchBudget(max_seconds=300.,seed=seed));layout=r.layout
                    record=dict(cost=r.best_cost,lp_calls=r.lp_calls,size_trials=r.size_trials,fast_scores=r.fast_scores,
                        sizing_evaluations=r.sizing_evaluations,objective_id=r.objective_id,diagnostics=r.diagnostics,
                        fixed_complete=r.lp_calls==112 and r.size_trials==3619 and r.fast_scores==4096 and r.sizing_evaluations==7)
                else:
                    layout,record=solve(problem,initial,guide.reference_model,guide.geometry_config,guide.annealing,policy,seed=seed,fixed=True)
                record.update(seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu)
                score=evaluate_solution(dict(positions=layout.tolist(),runtime=1.),baseline,inputs[5],inputs[2],inputs[3],inputs[4],inputs[1],reference,median_runtime=1.)
                record.update(official_cost=score.cost,feasible=bool(score.is_feasible and check_layout(problem,layout).is_feasible))
                results[method]=record
                with (a.output_dir/'layouts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(case=case,seed=seed,method=method,layout=layout.tolist()))+'\n')
                assert hashlib.sha256(np.asarray(initial.layout,dtype=float).tobytes()).hexdigest()==initial_hash
            row=dict(case=case,blocks=problem.block_count,index=index,seed=seed,initial_sha256=initial_hash,results=results);rows.append(row)
            with (a.output_dir/'records.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            print(json.dumps(dict(case=case,blocks=problem.block_count,seed=seed,costs={k:r['official_cost'] for k,r in results.items()},
                lp={k:r['lp_calls'] for k,r in results.items()},fast={k:r['fast_scores'] for k,r in results.items()})),flush=True)
    aggregate={}
    for method in ('v032','v017'):
        rs=[r['results'][method] for r in rows]
        aggregate[method]=dict(cost=compute_total_score([r['official_cost'] for r in rs],[r['blocks'] for r in rows]),
            runs=len(rs),feasible=sum(r['feasible'] for r in rs),lp_calls=sum(r['lp_calls'] for r in rs),
            size_trials=sum(r['size_trials'] for r in rs),fast_scores=sum(r['fast_scores'] for r in rs),fixed_complete=sum(r['fixed_complete'] for r in rs))
    result=dict(**config,aggregate=aggregate,pair=compare(rows,'v032','v017'),records=rows)
    (a.output_dir/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(aggregate=aggregate,pair=result['pair'])),flush=True)


if __name__=='__main__':main()

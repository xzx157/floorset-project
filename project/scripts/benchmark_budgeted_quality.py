"""Repeated timed comparison: archived v032, new raw allocator, budget forecast."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from project.scripts.benchmark_work_control import ROOT,V,load,system_sample
from project.scripts.experiment_store import sha256
from project.ml.layout_refinement.geometry import ProblemInput,check_layout
from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.validate import selected_cases
from project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from project.ml.layout_refinement.experiments.versions.v015_deferred_quality.search import GuidedTopologyRefiner,GuidedSearchBudget
from project.ml.layout_refinement.experiments.versions.v016_work_control.engine import solve
from project.ml.layout_refinement.experiments.versions.v016_work_control.model import load_model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--per-scale',type=int,default=1)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1])
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--sample-seed',type=int,default=20261222)
    a=p.parse_args()
    if a.output_dir.exists() or not a.output_dir.resolve().is_relative_to(ROOT/'project'):p.error('choose new project directory')
    cases=LazyGroupFlowCases(ROOT/'project/ml/initial_placement/data/transformer','validation')
    from iccad2026_evaluate import evaluate_solution,compute_total_score
    guide=load()
    model_path=V/'v016_work_control/checkpoints/budgeted_quality_20261123.npz'
    model=load_model(model_path)
    previous=GuidedTopologyRefiner.from_checkpoints(V/'v010_soft_observation/checkpoints/soft_observation_smoke_20261123.npz',
        V/'v013_calibrated_quality/checkpoints/references_20261123.npz',V/'v014_bounded_quality/checkpoints/post_sizing_forest_20261123.npz')
    a.output_dir.mkdir(parents=True)
    config=dict(source=cases.source,sample_seed=a.sample_seed,per_scale=a.per_scale,seeds=a.seeds,repeats=a.repeats,
        seconds=10.,final_cap=16,initial_cap=4,fast_scores=512,runtime_factor=1.,model_sha256=sha256(model_path),source_sha256=sha256(Path(__file__)))
    (a.output_dir/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    rows=[]
    for case,(shard,index) in enumerate(selected_cases(cases.data,a.per_scale,a.sample_seed)):
        inputs,reference=cases.solve_inputs(shard,index)
        problem=ProblemInput.from_solve(*inputs)
        start=time.perf_counter();initial=cases.initial(inputs);initial_seconds=time.perf_counter()-start
        m=cases.data.shards[shard][6][index].reshape(-1)
        baseline=dict(area_baseline=float(m[0]),hpwl_baseline=float(m[-2]+m[-1]))
        for seed in a.seeds:
            for repeat in range(a.repeats):
                methods=['v032','allocated_raw','allocated_budget'];offset=len(rows)%3;methods=methods[offset:]+methods[:offset]
                results={}
                for method in methods:
                    before=system_sample();start=time.perf_counter();cpu=time.process_time()
                    if method=='v032':
                        outcome=previous.refine(problem,initial,GuidedSearchBudget(seed=seed))
                        layout=outcome.layout
                        record=dict(cost=outcome.best_cost,lp_calls=outcome.lp_calls,size_trials=outcome.size_trials,
                            sizing_evaluations=outcome.sizing_evaluations,fast_scores=outcome.fast_scores,diagnostics=outcome.diagnostics)
                    else:
                        layout,record=solve(problem,initial,guide.policy,guide.reference_model,guide.geometry_config,guide.annealing,
                            fixed=False,seed=seed,final_cap=16,model=model if method=='allocated_budget' else None)
                    elapsed=time.perf_counter()-start;cpu=time.process_time()-cpu
                    score=evaluate_solution(dict(positions=layout.tolist(),runtime=1.),baseline,inputs[5],inputs[2],inputs[3],inputs[4],inputs[1],reference,median_runtime=1.)
                    record.update(official_cost=score.cost,feasible=bool(score.is_feasible and check_layout(problem,layout).is_feasible),
                        seconds=elapsed,cpu_seconds=cpu,system_before=before,system_after=system_sample())
                    results[method]=record
                    with (a.output_dir/'layouts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(case=case,seed=seed,repeat=repeat,method=method,layout=layout.tolist()))+'\n')
                row=dict(case=case,blocks=problem.block_count,index=index,seed=seed,repeat=repeat,initial_seconds=initial_seconds,results=results)
                rows.append(row)
                with (a.output_dir/'records.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                print(json.dumps(dict(case=case,blocks=problem.block_count,seed=seed,repeat=repeat,
                    costs={k:r['official_cost'] for k,r in results.items()},lp={k:r['lp_calls'] for k,r in results.items()})),flush=True)
    aggregate={}
    for method in ('v032','allocated_raw','allocated_budget'):
        records=[r['results'][method] for r in rows]
        aggregate[method]=dict(cost=compute_total_score([r['official_cost'] for r in records],[r['blocks'] for r in rows]),
            runs=len(records),feasible=sum(r['feasible'] for r in records),lp_calls=sum(r['lp_calls'] for r in records),
            mean_seconds=float(np.mean([r['seconds'] for r in records])))
    (a.output_dir/'summary.json').write_text(json.dumps(dict(**config,aggregate=aggregate,records=rows),indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(aggregate),flush=True)


if __name__=='__main__':main()

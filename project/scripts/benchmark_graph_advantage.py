"""Fresh-case comparison with the same inference: old/off/v018/centered PPO."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from project.scripts.benchmark_work_control import ROOT,V
from project.scripts.experiment_store import sha256
from project.scripts.analyze_work_control import compare
from project.ml.layout_refinement.geometry import ProblemInput,check_layout
from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.validate import selected_cases
from project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from project.ml.layout_refinement.experiments.versions.v015_deferred_quality.search import GuidedTopologyRefiner,GuidedSearchBudget
from project.ml.layout_refinement.experiments.versions.v018_graph_ppo.inference import load_refiner


class ObservedRefiner(GuidedTopologyRefiner):
    def _shortlist(self,env,limit):
        # Read-only audit after graph search; no altered scores or selection.
        nodes=sorted((repr(n.topology),hashlib.sha256(n.raw.tobytes()).hexdigest()) for n in env.cache.values())
        self.graph_signature=hashlib.sha256(repr(nodes).encode()).hexdigest()
        return super()._shortlist(env,limit)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--per-scale',type=int,default=2)
    p.add_argument('--seeds',type=int,nargs='+',default=[0])
    p.add_argument('--sample-seed',type=int,default=2026112408)
    p.add_argument('--timed',action='store_true')
    a=p.parse_args()
    if a.output_dir.exists() or not a.output_dir.resolve().is_relative_to(ROOT/'project'):p.error('choose new project outputs')
    cases=LazyGroupFlowCases(ROOT/'project/ml/initial_placement/data/transformer','validation')
    from iccad2026_evaluate import evaluate_solution,compute_total_score
    references=V/'v013_calibrated_quality/checkpoints/references_20261123.npz'
    forest=V/'v014_bounded_quality/checkpoints/post_sizing_forest_20261123.npz'
    paths={'v032':V/'v010_soft_observation/checkpoints/soft_observation_smoke_20261123.npz',
        'v018':V/'v018_graph_ppo/checkpoints/retrain_20261124/final.npz',
        'v019':V/'v019_graph_advantage/checkpoints/retrain_20261124/final.npz'}
    old=load_refiner(paths['v032'],references,forest,allow_parent=True);new=load_refiner(paths['v018'],references,forest)
    centered=load_refiner(paths['v019'],references,forest)
    models={}
    for name,base in (('v032',old),('no_actor',old),('v018',new),('v019',centered)):
        models[name]=ObservedRefiner(base.policy,base.reference_model,base.shortlist_model,
            replace(base.config,use_policy=name!='no_actor'),geometry_config=base.geometry_config,annealing=base.annealing)
    a.output_dir.mkdir(parents=True)
    config=dict(source=cases.source,seeds=a.seeds,sample_seed=a.sample_seed,per_scale=a.per_scale,fixed=not a.timed,
        policy_sha256={k:sha256(v) for k,v in paths.items()},reference_sha256=sha256(references),forest_sha256=sha256(forest),
        inference_implementation='unchanged_v015_GuidedTopologyRefiner',source_sha256=sha256(Path(__file__)))
    (a.output_dir/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8');rows=[]
    for case,(shard,index) in enumerate(selected_cases(cases.data,a.per_scale,a.sample_seed)):
        inputs,reference=cases.solve_inputs(shard,index);problem=ProblemInput.from_solve(*inputs);initial=cases.initial(inputs)
        initial_hash=hashlib.sha256(np.asarray(initial.layout).tobytes()).hexdigest()
        m=cases.data.shards[shard][6][index].reshape(-1);baseline=dict(area_baseline=float(m[0]),hpwl_baseline=float(m[-2]+m[-1]))
        for seed in a.seeds:
            names=['v032','no_actor','v018','v019'];offset=len(rows)%4;names=names[offset:]+names[:offset];results={}
            for name in names:
                model=models[name];model.graph_signature=None;start=time.perf_counter();cpu=time.process_time()
                r=model.refine(problem,initial,GuidedSearchBudget(max_seconds=10. if a.timed else 300.,seed=seed))
                elapsed=time.perf_counter()-start;cpu=time.process_time()-cpu
                score=evaluate_solution(dict(positions=r.layout.tolist(),runtime=1.),baseline,inputs[5],inputs[2],inputs[3],inputs[4],inputs[1],reference,median_runtime=1.)
                results[name]=dict(official_cost=score.cost,feasible=bool(score.is_feasible and check_layout(problem,r.layout).is_feasible),
                    cost=r.best_cost,lp_calls=r.lp_calls,size_trials=r.size_trials,fast_scores=r.fast_scores,sizing_evaluations=r.sizing_evaluations,
                    expansions=r.expansions,graph_signature=model.graph_signature,diagnostics=r.diagnostics,seconds=elapsed,cpu_seconds=cpu,
                    fixed_complete=not a.timed and r.lp_calls==112 and r.size_trials==3619 and r.fast_scores==4096 and r.sizing_evaluations==7)
                with (a.output_dir/'layouts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(case=case,seed=seed,method=name,layout=r.layout.tolist()))+'\n')
                assert hashlib.sha256(np.asarray(initial.layout).tobytes()).hexdigest()==initial_hash
            row=dict(case=case,blocks=problem.block_count,index=index,seed=seed,initial_sha256=initial_hash,results=results);rows.append(row)
            with (a.output_dir/'records.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            print(json.dumps(dict(case=case,blocks=problem.block_count,seed=seed,
                costs={k:v['official_cost'] for k,v in results.items()},lp={k:v['lp_calls'] for k,v in results.items()},
                complete={k:v['fixed_complete'] for k,v in results.items()},actor_changes_graph=results['v032']['graph_signature']!=results['v019']['graph_signature'])),flush=True)
    aggregate={}
    for name in models:
        rs=[r['results'][name] for r in rows]
        aggregate[name]=dict(cost=compute_total_score([r['official_cost'] for r in rs],[r['blocks'] for r in rows]),
            runs=len(rs),feasible=sum(r['feasible'] for r in rs),lp_calls=sum(r['lp_calls'] for r in rs),size_trials=sum(r['size_trials'] for r in rs),
            fast_scores=sum(r['fast_scores'] for r in rs),fixed_complete=sum(r['fixed_complete'] for r in rs),seconds=sum(r['seconds'] for r in rs))
    evidence=dict(**config,aggregate=aggregate,pairs=[compare(rows,'v032','v019'),compare(rows,'no_actor','v019'),compare(rows,'v018','v019')],records=rows)
    (a.output_dir/'summary.json').write_text(json.dumps(evidence,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(aggregate=aggregate,pairs=evidence['pairs'])),flush=True)


if __name__=='__main__':main()

"""Evaluate the entire deployment shortlist; no missing-action labels in PPO."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
from project.scripts.benchmark_work_control import ROOT,V,load
from project.scripts.experiment_store import sha256
from project.ml.layout_refinement.geometry import ProblemInput
from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.validate import selected_cases
from project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from project.ml.layout_refinement.experiments.versions.v016_work_control.engine import size_pass,metrics
from project.ml.layout_refinement.experiments.versions.v017_selection_ppo.search import prepare,candidate_seed
from project.ml.layout_refinement.experiments.versions.v017_selection_ppo.features import candidate_features,STATIC_FEATURES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=('training','validation'),required=True)
    p.add_argument('--per-scale',type=int,required=True)
    p.add_argument('--sample-seed',type=int,default=2026112401)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    if a.output_dir.exists() or not a.output_dir.resolve().is_relative_to(ROOT/'project'):p.error('choose a new project directory')
    cases=LazyGroupFlowCases(ROOT/'project/ml/initial_placement/data/transformer',a.split)
    from iccad2026_evaluate import compute_cost
    guide=load();a.output_dir.mkdir(parents=True)
    config=dict(split=a.split,source=cases.source,per_scale=a.per_scale,sample_seed=a.sample_seed,fast_limit=4096,pool_limit=24,
        initial_cap=16,budget_grid=[8,16],raw_window=128,raw_keep=8,feature_names=STATIC_FEATURES,geometry=asdict(guide.geometry_config),annealing=asdict(guide.annealing),
        reference_sha256=sha256(V/'v013_calibrated_quality/checkpoints/references_20261123.npz'),
        source_sha256={str(f.relative_to(ROOT)):sha256(f) for f in [Path(__file__),*sorted((V/'v017_selection_ppo').glob('*.py'))]})
    (a.output_dir/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    total_lp=0
    for case,(shard,index) in enumerate(selected_cases(cases.data,a.per_scale,a.sample_seed)):
        inputs,_=cases.solve_inputs(shard,index);problem=ProblemInput.from_solve(*inputs)
        initial=np.asarray(cases.initial(inputs).layout,dtype=float);seed=a.sample_seed+case
        env,baseline,root,g,pool=prepare(problem,initial,guide.reference_model,guide.geometry_config,guide.annealing,seed,time.perf_counter()+300)
        features=candidate_features(env,pool);baseline_cost=metrics(env.objective,baseline)[0]
        truth=cases.data.shards[shard][6][index].reshape(-1);wr=max(float(truth[-2]+truth[-1]),1e-6);ar=max(float(truth[0]),1e-6)
        official=lambda m:float(compute_cost(m[0]/wr-1,m[1]/ar-1,m[2],1.,True))
        table=dict(group=cases.data.records[shard]['sha256']+':'+str(index),blocks=problem.block_count,index=index,case=case,seed=seed,
            baseline_cost=baseline_cost,baseline_metrics=metrics(env.objective,baseline)[1],
            baseline_official_cost=official(metrics(env.objective,baseline)[1]),features=features.tolist(),
            raw_costs=[n.raw_cost for n in pool],costs={'8':[],'16':[]},official_costs={'8':[],'16':[]},
            graph=g,root=root,lp_calls=root['actual_lp'],censored=0)
        for rank,node in enumerate(pool):
            layout,r=size_pass(env,env.state(node),guide.geometry_config,guide.annealing,16,time.perf_counter()+60,1.,candidate_seed(node,seed))
            table['lp_calls']+=r['actual_lp']
            for cap in (8,16):
                prefix=[x for x in r['trace'] if x['lp']==cap]
                observed=prefix[-1] if prefix else None
                table['costs'][str(cap)].append(observed['cost'] if observed else None)
                table['official_costs'][str(cap)].append(official(observed['metrics']) if observed else None)
                table['censored']+=observed is None
            with (a.output_dir/'candidates.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(dict(group=table['group'],rank=rank,topology=asdict(node.topology),raw=node.raw.tolist(),
                    layout=layout.tolist(),baseline=baseline.tolist(),initial=initial.tolist(),record=r),allow_nan=False)+'\n')
        with (a.output_dir/'tables.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(table,allow_nan=False)+'\n')
        total_lp+=table['lp_calls']
        print(json.dumps(dict(split=a.split,case=case,blocks=problem.block_count,candidates=len(pool),lp_calls=table['lp_calls'],censored=table['censored'])),flush=True)
    (a.output_dir/'summary.json').write_text(json.dumps(dict(**config,lp_calls=total_lp,tables_sha256=sha256(a.output_dir/'tables.jsonl')),indent=2),encoding='utf-8')


if __name__=='__main__':main()

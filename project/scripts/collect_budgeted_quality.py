"""Collect best-so-far LP prefixes without training/validation problem overlap."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
from project.scripts.benchmark_work_control import ROOT, V, load
from project.scripts.experiment_store import sha256
from project.ml.layout_refinement.geometry import ProblemInput, check_layout
from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.validate import selected_cases
from project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.environment import CalibratedEnvironment
from project.ml.layout_refinement.experiments.versions.v016_work_control.engine import size_pass, graph, CAPS, BUDGET_FEATURES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', required=True, choices=('training','validation'))
    p.add_argument('--per-scale', type=int, required=True)
    p.add_argument('--sample-seed', type=int, default=20261221)
    p.add_argument('--candidates', type=int, default=4)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    if a.output_dir.exists() or not a.output_dir.resolve().is_relative_to(ROOT/'project') or min(a.per_scale,a.candidates)<1:
        p.error('choose a new project directory and positive sample counts')
    cases=LazyGroupFlowCases(ROOT/'project/ml/initial_placement/data/transformer',a.split)
    guide=load()
    a.output_dir.mkdir(parents=True)
    config=dict(split=a.split,source=cases.source,per_scale=a.per_scale,sample_seed=a.sample_seed,
        candidates=a.candidates,pool=512,initial_cap=4,budget_grid=CAPS,feature_names=BUDGET_FEATURES,
        search_config=asdict(guide.geometry_config),annealing=asdict(guide.annealing),
        actor_sha256=sha256(V/'v010_soft_observation/checkpoints/soft_observation_smoke_20261123.npz'),
        reference_sha256=sha256(V/'v013_calibrated_quality/checkpoints/references_20261123.npz'),
        per_lp_seconds=1.,sizing_seconds=60.,
        source_sha256={str(f.relative_to(ROOT)):sha256(f) for f in [Path(__file__),*sorted((V/'v016_work_control').glob('*.py'))]})
    (a.output_dir/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    from iccad2026_evaluate import compute_cost
    completed=censored=0
    for case,(shard,index) in enumerate(selected_cases(cases.data,a.per_scale,a.sample_seed)):
        inputs,_=cases.solve_inputs(shard,index)
        problem=ProblemInput.from_solve(*inputs)
        initial=np.asarray(cases.initial(inputs).layout,dtype=float)
        if not check_layout(problem,initial).is_feasible:raise ValueError('illegal initial layout')
        env=CalibratedEnvironment(problem,initial,guide.geometry_config.extend_factor,guide.reference_model)
        baseline,root=size_pass(env,env.legacy.initial,guide.geometry_config,guide.annealing,4,time.perf_counter()+60,1.,0)
        if env.objective.measure(initial)[0]<env.objective.measure(baseline)[0]:baseline=initial
        env.set_baseline(baseline)
        g=graph(env,guide,512,a.sample_seed+case,time.perf_counter()+60)
        ordered=[];seen=set()
        for n in sorted(env.cache.values(),key=lambda n:n.raw_cost):
            key=np.round(n.raw,8).tobytes()
            if n is not env.root and key not in seen:ordered.append(n);seen.add(key)
        chosen=ordered[:min(2,a.candidates)]
        for n in sorted(ordered[:24],key=lambda n:(-n.prior,n.raw_cost)):
            if len(chosen)>=min(3,a.candidates):break
            if n not in chosen:chosen.append(n)
        rest=[n for n in ordered if n not in chosen]
        for i in np.linspace(0,len(rest)-1,min(len(rest),a.candidates-len(chosen))).astype(int):chosen.append(rest[i])
        truth=cases.data.shards[shard][6][index].reshape(-1)
        refs=[max(float(truth[-2]+truth[-1]),1e-6),max(float(truth[0]),1e-6)]
        group=cases.data.records[shard]['sha256']+':'+str(index)
        for rank,node in enumerate(chosen):
            optimized,record=size_pass(env,env.state(node),guide.geometry_config,guide.annealing,16,time.perf_counter()+60,1.,(rank+1)*guide.geometry_config.steps_per_episode)
            common=dict(group=group,case=case,blocks=problem.block_count,index=index,rank=rank,depth=node.depth,
                raw_metrics=node.raw_metrics,calibrated_raw_cost=node.raw_cost,
                predicted_references=[env.objective.wire_reference,env.objective.area_reference])
            for cap in CAPS:
                available=[r for r in record['trace'] if r['lp']==cap]
                prefix=available[-1] if available else None
                target=None;actual_cost=None
                if prefix is not None:
                    m=prefix['metrics']
                    target=[float(np.log((m[k]+1e-9)/(node.raw_metrics[k]+1e-9))) for k in (0,1)]+[m[2]-node.raw_metrics[2]]
                    actual_cost=float(compute_cost(m[0]/refs[0]-1,m[1]/refs[1]-1,m[2],1.,True))
                row=dict(**common,cap=cap,features=[*env.observations([node])[0].tolist(),float(np.log2(cap)/4)],
                    target=target,actual_cost=actual_cost,feasible=True,censored=prefix is None,prefix=prefix,
                    actual_lp=record['actual_lp'],attempts=record['attempts'],failures=record['failures'])
                with (a.output_dir/'records.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                completed+=prefix is not None;censored+=prefix is None
            artifact=dict(**common,topology=asdict(node.topology),raw=node.raw.tolist(),initial=initial.tolist(),
                optimized=optimized.tolist(),root=root,graph=g,full_evaluation=record)
            with (a.output_dir/'candidates.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(artifact,allow_nan=False)+'\n')
        print(json.dumps(dict(split=a.split,case=case,blocks=problem.block_count,completed=completed,censored=censored)),flush=True)
    result=dict(**config,completed_prefixes=completed,censored_prefixes=censored,records_sha256=sha256(a.output_dir/'records.jsonl'))
    (a.output_dir/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()

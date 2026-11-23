"""Minimal graph-policy retraining with real final layout rewards."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from project.scripts.benchmark_work_control import ROOT,V
from project.scripts.experiment_store import sha256
from project.ml.layout_refinement.geometry import ProblemInput
from ..v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from ..v010_soft_observation.policy import PPOTrainer
from .inference import load_refiner
from .rollout import collect


def read_cases(folder):
    config=json.loads((folder/'config.json').read_text())
    if config['split']!='training':raise ValueError('training split required')
    data=LazyGroupFlowCases(ROOT/'project/ml/initial_placement/data/transformer','training')
    tables=[json.loads(s) for s in (folder/'tables.jsonl').read_text().splitlines()]
    geometry={}
    with (folder/'candidates.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line)
            if r['rank']==0:geometry[r['group']]=r
    shards={r['sha256']:i for i,r in enumerate(data.data.records)};cases=[]
    for t in tables:
        g=t['group'];digest,index=g.rsplit(':',1);inputs,_=data.solve_inputs(shards[digest],int(index))
        if t['root']['actual_lp']!=16:continue
        record=geometry[g]
        cases.append(dict(group=g,blocks=t['blocks'],problem=ProblemInput.from_solve(*inputs),
            initial=np.asarray(record['initial'],dtype=float),baseline=np.asarray(record['baseline'],dtype=float),cache={}))
    return cases,config


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--updates',type=int,default=24)
    p.add_argument('--graphs-per-update',type=int,default=2)
    p.add_argument('--seed',type=int,default=2026112405)
    a=p.parse_args()
    if a.output_dir.exists() or a.graphs_per_update<2 or a.updates<3:p.error('new output, >=2 graphs per batch and >=3 updates required')
    actor=V/'v010_soft_observation/checkpoints/soft_observation_smoke_20261123.npz'
    reference=V/'v013_calibrated_quality/checkpoints/references_20261123.npz'
    forest=V/'v014_bounded_quality/checkpoints/post_sizing_forest_20261123.npz'
    guide=load_refiner(actor,reference,forest,allow_parent=True);policy=guide.policy
    # The old critic predicted an old reward. Retain the actor and reset only its value output.
    policy.parameters['critic_out'][:]=0.;policy.parameters['critic_offset'][:]=0.
    cases,config=read_cases(a.training)
    if len(cases)<24 or {c['blocks'] for c in cases}!={21,40,60,80,101,120}:raise ValueError('incomplete scale coverage')
    rng=np.random.default_rng(a.seed);scales=sorted({c['blocks'] for c in cases})
    pools={n:list(rng.permutation([i for i,c in enumerate(cases) if c['blocks']==n])) for n in scales}
    trainer=PPOTrainer(policy,a.seed,rate=.0003,entropy=.01)
    a.output_dir.mkdir(parents=True)
    metadata=dict(policy.metadata,training_version='v018_graph_ppo',reward_evaluator='v018_calibrated_graph',
        reward='100_log_initial_sized_over_final_best',reference_sha256=sha256(reference),forest_sha256=sha256(forest),
        parent_sha256=sha256(actor),graph_config=vars(guide.config),training_split='training',source=config['source'],
        training_tables_sha256=sha256(a.training/'tables.jsonl'),seed=a.seed,learning_rate=.0003,
        critic_reset='output_head_and_offset',ranking='Plackett_Luce_full_menu',gamma=1.,gae_lambda=1.,
        graph_role_preserved=True,network_preserved=True,training_groups=[c['group'] for c in cases],
        source_sha256={p.name:sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))})
    policy.save(a.output_dir/'initial.npz',metadata)
    history=[];total_lp=total_rank=total_graphs=0
    def save_geometry(r):
        with (a.output_dir/'geometry.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
    for update in range(1,a.updates+1):
        started=time.perf_counter();batch=[];logs=[]
        fraction=(update-1)/a.updates;limit=512 if fraction<.5 else 1024 if fraction<.75 else 4096
        for j in range(a.graphs_per_update):
            number=(update-1)*a.graphs_per_update+j
            scale=scales[number%len(scales)];pool=pools[scale]
            case=cases[int(pool[(number//len(scales))%len(pool)])]
            path,bootstrap,record=collect(case,guide,rng,limit,output=save_geometry)
            if not path or not record['complete']:raise RuntimeError('incomplete graph reward: '+json.dumps(record))
            batch.append((path,bootstrap));logs.append(dict(group=case['group'],blocks=case['blocks'],**record))
            total_lp+=record['new_lp_calls'];total_rank+=len(path);total_graphs+=1
        evidence=trainer.update(batch,epochs=2,batch_size=128,gamma=1.,gae_lambda=1.)
        transitions=[t for path,_ in batch for t in path];entropy=[];kl=[]
        for i in np.linspace(0,len(transitions)-1,min(256,len(transitions))).astype(int):
            t=transitions[i];_,logp,prob=policy.distribution(t.moves);delta=logp[t.action]-t.logp
            entropy.append(float(-(prob*logp).sum()/np.log(len(prob))));kl.append(float(np.exp(delta)-1-delta))
        row=dict(update=update,fast_limit=limit,**evidence,graphs=logs,new_lp_calls=sum(r['new_lp_calls'] for r in logs),
            mean_reward=float(np.mean([r['reward'] for r in logs])),normalized_entropy=float(np.mean(entropy)),
            approximate_kl=float(np.mean(kl)),seconds=time.perf_counter()-started)
        history.append(row)
        with (a.output_dir/'training.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        if update%8==0 or update==a.updates:policy.save(a.output_dir/f'graph_u{update:03d}.npz',dict(metadata,updates=update,rank_draws=total_rank,graphs=total_graphs))
        print(json.dumps({k:v for k,v in row.items() if k!='graphs'}),flush=True)
    final=dict(metadata,updates=a.updates,rank_draws=total_rank,graphs=total_graphs,new_training_lp_calls=total_lp)
    policy.save(a.output_dir/'final.npz',final)
    (a.output_dir/'report.json').write_text(json.dumps(dict(metadata=final,checkpoint_sha256=sha256(a.output_dir/'final.npz'),history=history),indent=2),encoding='utf-8')


if __name__=='__main__':main()

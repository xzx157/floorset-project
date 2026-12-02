"""Same topology-ranking PPO, with a stop-gradient greedy return baseline."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from project.scripts.benchmark_work_control import V
from project.scripts.experiment_store import sha256
from ..v003_topology_ppo.ecbl import ECBL
from ..v010_soft_observation.policy import PPOTrainer
from ..v018_graph_ppo.inference import load_refiner
from ..v018_graph_ppo.train import read_cases
from ..v018_graph_ppo.rollout import collect


def centered_return(initial,greedy,sampled):
    if min(initial,greedy,sampled)<=0:raise ValueError('positive layout costs required')
    raw=100*np.log(initial/sampled);baseline=100*np.log(initial/greedy)
    return float(raw-baseline),float(raw),float(baseline)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,required=True)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--updates',type=int,default=18)
    p.add_argument('--seed',type=int,default=2026112409)
    a=p.parse_args()
    if a.output_dir.exists() or a.updates<1:p.error('choose new outputs and positive update count')
    reference=V/'v013_calibrated_quality/checkpoints/references_20261123.npz'
    forest=V/'v014_bounded_quality/checkpoints/post_sizing_forest_20261123.npz'
    guide=load_refiner(a.parent/'final.npz',reference,forest);policy=guide.policy
    policy.parameters['critic_out'][:]=0.;policy.parameters['critic_offset'][:]=0.
    cases,source_config=read_cases(a.training);by_group={c['group']:c for c in cases};reused=0
    with (a.parent/'geometry.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line);d=r['topology'];topology=ECBL(tuple(d['order']),tuple(d['direction']),tuple(d['cover']),d['block_count'])
            by_group[r['group']]['cache'][(repr(topology),r['seed'])]={k:v for k,v in r.items() if k not in ('group','topology','seed')};reused+=1
    rng=np.random.default_rng(a.seed);scales=sorted({c['blocks'] for c in cases})
    pools={n:list(rng.permutation([i for i,c in enumerate(cases) if c['blocks']==n])) for n in scales}
    trainer=PPOTrainer(policy,a.seed,rate=.0003,entropy=.01);a.output_dir.mkdir(parents=True)
    metadata=dict(policy.metadata,training_version='v019_graph_advantage',reward_baseline='stop_gradient_same_policy_greedy',
        reward='100_log_greedy_over_sampled_best',parent_sha256=sha256(a.parent/'final.npz'),seed=a.seed,
        inherited_geometry_records=reused,critic_reset='output_head_and_offset',graph_role_preserved=True,network_preserved=True,
        reference_sha256=sha256(reference),source_sha256={p.name:sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))})
    history=[];total_lp=total_draws=0
    def save_geometry(r):
        with (a.output_dir/'geometry.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
    for update in range(1,a.updates+1):
        started=time.perf_counter();batch=[];records=[]
        for j in range(2):
            number=(update-1)*2+j;scale=scales[number%len(scales)];pool=pools[scale]
            case=cases[int(pool[(number//len(scales))%len(pool)])]
            _,_,greedy=collect(case,guide,rng,4096,stochastic=False,output=save_geometry)
            path,bootstrap,sampled=collect(case,guide,rng,4096,stochastic=True,output=save_geometry)
            if not path or not greedy['complete'] or not sampled['complete']:raise RuntimeError('incomplete centered-reward episode')
            reward,raw,baseline=centered_return(sampled['baseline_cost'],greedy['best_cost'],sampled['best_cost'])
            path[-1].reward=reward;batch.append((path,bootstrap))
            total_lp+=greedy['new_lp_calls']+sampled['new_lp_calls'];total_draws+=len(path)
            records.append(dict(group=case['group'],blocks=case['blocks'],reward=reward,raw_reward=raw,baseline_reward=baseline,
                sampled_best=sampled['best_cost'],greedy_best=greedy['best_cost'],new_lp_calls=greedy['new_lp_calls']+sampled['new_lp_calls'],
                cached_evaluations=greedy['cached_evaluations']+sampled['cached_evaluations'],rank_draws=len(path)))
        metrics=trainer.update(batch,epochs=2,batch_size=128,gamma=1.,gae_lambda=1.)
        row=dict(update=update,**metrics,records=records,new_lp_calls=sum(r['new_lp_calls'] for r in records),
            mean_centered_return=float(np.mean([r['reward'] for r in records])),mean_raw_return=float(np.mean([r['raw_reward'] for r in records])),
            seconds=time.perf_counter()-started);history.append(row)
        with (a.output_dir/'training.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        if update%6==0:policy.save(a.output_dir/f'graph_u{update:03d}.npz',dict(metadata,updates=update,rank_draws=total_draws))
        print(json.dumps({k:v for k,v in row.items() if k!='records'}),flush=True)
    metadata.update(updates=a.updates,rank_draws=total_draws,graphs=2*a.updates,greedy_baseline_graphs=2*a.updates,new_training_lp_calls=total_lp)
    policy.save(a.output_dir/'final.npz',metadata)
    (a.output_dir/'report.json').write_text(json.dumps(dict(metadata=metadata,checkpoint_sha256=sha256(a.output_dir/'final.npz'),history=history),indent=2),encoding='utf-8')


if __name__=='__main__':main()

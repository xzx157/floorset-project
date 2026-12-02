"""Whole-problem held-out selection, imitation warm start and actual PPO updates."""
import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
from project.scripts.experiment_store import sha256
from .features import STATIC_FEATURES
from .policy import Policy,PPOTrainer
from .simulator import rollout


def evaluate(tables,policy,method='greedy'):
    rows=[]
    for t in tables:
        for lp in (8,16):
            for slots in (1,3,5):
                _,_,r=rollout(t,policy,np.random.default_rng(20261124),lp=lp,slots=slots,method=method)
                costs=t['costs'][str(lp)];chosen=r['chosen']
                best_index=min(chosen,key=lambda i:costs[i])
                official=t['baseline_official_cost'] if t['baseline_cost']<=costs[best_index] else t['official_costs'][str(lp)][best_index]
                rows.append(dict(group=t['group'],blocks=t['blocks'],lp=lp,slots=slots,cost=r['cost'],official_cost=official,chosen=chosen))
    weights=np.exp(np.array([r['blocks'] for r in rows])/12)
    return dict(weighted_official_cost=float(np.average([r['official_cost'] for r in rows],weights=weights)),
        weighted_calibrated_cost=float(np.average([r['cost'] for r in rows],weights=weights)),rows=rows)


def warm_update(policy,tables,rng,optimizer,batch=24):
    grads={k:np.zeros_like(v) for k,v in policy.parameters.items()};loss=0.
    for _ in range(batch):
        t=tables[int(rng.integers(len(tables)))];lp=int(rng.choice([8,16]));costs=np.array(t['costs'][str(lp)])
        remaining=list(range(1,len(costs)));best=min(t['baseline_cost'],costs[0])
        for _ in range(int(rng.integers(5))):
            i=remaining.pop(int(rng.integers(len(remaining))));best=min(best,costs[i])
        _,x=policy.inputs(np.asarray(t['features'])[remaining],np.asarray(t['raw_costs'])[remaining],best,t['baseline_cost'],int(rng.integers(1,6)),lp,len(costs))
        target=-np.log(costs[remaining])/.04;target-=target.max();target=np.exp(target);target/=target.sum()
        hidden,logp,prob=policy.distribution(x);g=(prob-target)/batch
        grads['actor_out']+=hidden.T@g
        back=g[:,None]*policy.parameters['actor_out']*(1-hidden**2)
        grads['actor_w']+=x.T@back;grads['actor_b']+=back.sum(axis=0)
        loss-=float(target@logp)/batch
    optimizer.iteration+=1
    norm=np.sqrt(sum(float((g*g).sum()) for g in grads.values()));factor=max(1.,norm)
    for name,g in grads.items():
        g/=factor;optimizer.m[name]=.9*optimizer.m[name]+.1*g;optimizer.v[name]=.999*optimizer.v[name]+.001*g*g
        policy.parameters[name]-=optimizer.rate*(optimizer.m[name]/(1-.9**optimizer.iteration))/(np.sqrt(optimizer.v[name]/(1-.999**optimizer.iteration))+1e-8)
    return loss


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--updates',type=int,default=192)
    p.add_argument('--episodes-per-update',type=int,default=48)
    p.add_argument('--seed',type=int,default=20261124)
    a=p.parse_args()
    if a.output_dir.exists() or min(a.updates,a.episodes_per_update)<1:p.error('choose new outputs and positive counts')
    config=json.loads((a.training/'config.json').read_text())
    if config['split']!='training':raise ValueError('PPO fitting requires audited training data')
    all_tables=[json.loads(s) for s in (a.training/'tables.jsonl').read_text().splitlines()]
    usable=[t for t in all_tables if not t['censored'] and len(t['features'])>=7 and t['root']['actual_lp']==16]
    heldout=set()
    for n in sorted({t['blocks'] for t in usable}):heldout.add(sorted(t['group'] for t in usable if t['blocks']==n)[-1])
    fit=[t for t in usable if t['group'] not in heldout];check=[t for t in usable if t['group'] in heldout]
    if len(check)!=6 or len(fit)<18:raise ValueError('insufficient complete whole-problem training groups')
    x=np.concatenate([t['features'] for t in fit]);mean=x.mean(axis=0);scale=np.maximum(x.std(axis=0),.02)
    policy=Policy(a.seed,mean=mean,scale=scale);initial=copy.deepcopy(policy)
    a.output_dir.mkdir(parents=True)
    meta=dict(training_split='training',reward='best_log_improvement/v1',role='shortlist_selection',training_version='v017_selection_ppo',
        hidden=64,geometry=config['geometry'],annealing=config['annealing'],reference_sha256=config['reference_sha256'],
        fast_limit=4096,pool_limit=24,raw_window=128,raw_keep=8,initial_cap=16,budget_grid=[8,16],heldout_training_groups=sorted(heldout),
        training_groups=[t['group'] for t in fit],training_tables_sha256=sha256(a.training/'tables.jsonl'),
        environment='fully_observed_counterfactual_table; only selected outcomes enter policy state',source=config['source'],
        seed=a.seed,learning_rate=.0003,entropy=.01,clip=.2,episodes_per_update=a.episodes_per_update,
        warm_rate=.001,warm_updates=512,warm_batch=24,epochs=4,gamma=1.,gae_lambda=1.)
    history=[];trials=[]
    def save(model,name,stage,steps):
        model.metadata=dict(meta,stage=stage,training_steps=steps)
        path=a.output_dir/(name+'.npz');model.save(path)
        evidence=evaluate(check,model)
        trial=dict(name=name,stage=stage,steps=steps,weighted_official_cost=evidence['weighted_official_cost'],
            weighted_calibrated_cost=evidence['weighted_calibrated_cost'],sha256=sha256(path))
        trials.append(trial);return trial
    save(initial,'initial','random_initialization',0)
    rng=np.random.default_rng(a.seed);optimizer=PPOTrainer(policy,a.seed,rate=.001)
    for update in range(1,513):
        loss=warm_update(policy,fit,rng,optimizer)
        if update in (128,256,512):
            result=save(policy,f'warm_{update:03d}','supervised_warm_start',update*24)
            print(json.dumps(dict(stage='warm',update=update,loss=loss,heldout_cost=result['weighted_official_cost'])),flush=True)
    best_warm=min((t for t in trials if t['stage']=='supervised_warm_start'),key=lambda t:t['weighted_official_cost'])
    warm=Policy.load(a.output_dir/(best_warm['name']+'.npz'))
    weights=np.exp((np.array([t['blocks'] for t in fit])-120)/12);weights=.5*weights/weights.sum()+.5/len(fit)
    for name,start_model in (('cold',initial),('warmppo',warm)):
        model=copy.deepcopy(start_model);trainer=PPOTrainer(model,a.seed,rate=.0003,entropy=.01)
        rng=np.random.default_rng(a.seed);steps=0
        for update in range(1,a.updates+1):
            started=time.perf_counter();trajectories=[]
            for _ in range(a.episodes_per_update):
                t=fit[int(rng.choice(len(fit),p=weights))]
                path,bootstrap,_=rollout(t,model,rng,lp=int(rng.choice([8,16])),slots=int(rng.integers(1,6)))
                trajectories.append((path,bootstrap))
            transitions=[t for path,_ in trajectories for t in path];steps+=len(transitions)
            metrics=trainer.update(trajectories,epochs=4,batch_size=64,gamma=1.,gae_lambda=1.)
            entropies=[];kls=[];maxima=[]
            for t in transitions:
                _,lp,prob=model.distribution(t.moves);delta=lp[t.action]-t.logp
                kls.append(np.exp(delta)-1-delta);entropies.append(float(-(prob*lp).sum()/np.log(len(prob))));maxima.append(float(prob.max()))
            record=dict(stage=name,update=update,steps=steps,**metrics,normalized_entropy=float(np.mean(entropies)),
                approximate_kl=float(np.mean(kls)),max_probability=float(np.mean(maxima)),
                positive_reward_fraction=float(np.mean([t.reward>1e-10 for t in transitions])),
                mean_return=float(np.mean([sum(t.reward for t in path) for path,_ in trajectories])),seconds=time.perf_counter()-started)
            history.append(record)
            with (a.output_dir/'training.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
            if update%32==0 or update==a.updates:
                result=save(model,f'{name}_{update:03d}',name,steps)
                print(json.dumps(dict(**record,heldout_cost=result['weighted_official_cost'])),flush=True)
    eligible=[t for t in trials if t['stage'] in ('cold','warmppo')]
    selected=min(eligible,key=lambda t:(t['weighted_official_cost'],t['steps']))
    selected_model=Policy.load(a.output_dir/(selected['name']+'.npz'))
    selected_model.metadata.update(selected_checkpoint=selected['name'],selection='whole-problem held-out training groups only')
    selected_model.save(a.output_dir/'selected.npz')
    report=dict(metadata=meta,training_problems=len(fit),heldout_problems=len(check),excluded_tables=len(all_tables)-len(usable),
        best_warm=best_warm,selected=selected,selected_sha256=sha256(a.output_dir/'selected.npz'),trials=trials,
        heldout_baselines={k:evaluate(check,initial,k)['weighted_official_cost'] for k in ('raw','random')},
        training_transitions={k:sum(r['transitions'] for r in history if r['stage']==k) for k in ('cold','warmppo')},
        source_sha256={p.name:sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))})
    (a.output_dir/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('selected','selected_sha256','training_transitions','heldout_baselines','best_warm')}),flush=True)


if __name__=='__main__':main()

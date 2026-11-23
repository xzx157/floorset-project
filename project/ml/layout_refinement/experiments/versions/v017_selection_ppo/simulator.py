"""On-policy slate episodes backed by fully evaluated counterfactual tables."""
import numpy as np
from .policy import Transition


def rollout(table,policy,rng,*,lp=16,slots=5,method='sample'):
    if lp not in (8,16) or not 1<=slots<=5:raise ValueError('unsupported episode budget')
    costs=np.asarray(table['costs'][str(lp)],dtype=float)
    raw=np.asarray(table['raw_costs'],dtype=float);features=np.asarray(table['features'],dtype=float)
    # Raw winner is protected, evaluated first, and never sampled again.
    best=min(float(table['baseline_cost']),float(costs[0]));baseline=float(table['baseline_cost'])
    remaining=list(range(1,len(costs)));path=[];chosen=[0]
    for step in range(min(slots,len(remaining))):
        state,moves=policy.inputs(features[remaining],raw[remaining],best,baseline,slots-step,lp,len(costs))
        _,logp,prob=policy.distribution(moves)
        if method=='sample':action=int(rng.choice(len(remaining),p=prob))
        elif method=='greedy':action=int(np.argmax(logp))
        elif method=='raw':action=0
        elif method=='random':action=int(rng.integers(len(remaining)))
        else:raise ValueError('unknown selection method')
        index=remaining.pop(action);chosen.append(index)
        following=min(best,float(costs[index]));reward=100*np.log(best/following)
        path.append(Transition(state,moves,action,float(logp[action]),policy.value(state),float(reward)))
        best=following
    return path,0.,dict(cost=best,chosen=chosen,return_=sum(t.reward for t in path))

"""Train the existing graph-ranking actor, not an LP-selection policy."""
from dataclasses import asdict
import hashlib
import time
import numpy as np
from ..v003_topology_ppo.ppo import Transition
from ..v013_calibrated_quality.environment import CalibratedEnvironment
from ..v013_calibrated_quality.sizing import evaluate_sizes
from ..v002_fixed_rooms.checks import check_layout


def menu_ranking(policy,state,moves,rng,stochastic=True):
    """PL ranking logs every random decision that determines deployed priors."""
    _,scores,_=policy.distribution(moves)
    order=np.argsort(-(scores+rng.gumbel(size=len(scores)) if stochastic else scores),kind='stable')
    path=[];remaining=list(range(len(scores)));value=policy.value(state)
    if stochastic:
        for index in order[:-1]:
            index=int(index);local=remaining.index(index);s=scores[remaining]
            logden=float(s.max()+np.log(np.exp(s-s.max()).sum()))
            path.append(Transition(state.copy(),moves[remaining].copy(),local,float(scores[index]-logden),value,0.))
            remaining.pop(local)
    priors=np.full(len(order),.5)
    if np.ptp(scores)>1e-12:
        for rank,index in enumerate(order):priors[index]=1-rank/max(1,len(order)-1)
    return priors,path


def graph_rollout(env,guide,fast_limit,rng,*,stochastic=True,proposal_seed=0):
    """The same parent/children/frontier rules as v013/v015 inference."""
    cfg=guide.config;frontier={env.root.topology:env.root};path=[];expansions=0;menus=[]
    proposals=np.random.default_rng(proposal_seed)
    while frontier and expansions<256 and env.counts['fast_scores']<fast_limit and env.counts['topology_trials']<16384:
        if cfg.use_policy and expansions%cfg.policy_expand_every==cfg.policy_expand_every-1:
            parent=min(frontier.values(),key=lambda n:(-n.prior,n.snapshot.cost,n.depth))
        else:parent=min(frontier.values(),key=lambda n:(n.snapshot.cost,n.depth))
        frontier.pop(parent.topology)
        if parent.depth>=cfg.max_depth:continue
        nodes,actions=env.candidates(parent,cfg.candidate_pool,cfg.guided_swaps,16384,fast_limit,proposals,lambda:False)
        expansions+=1;menus.append(len(nodes))
        if nodes and cfg.use_policy:
            moves=env.move_features(parent,nodes,actions,guide.geometry_config.steps_per_episode)
            state=env.state_features(parent,(parent.depth%guide.geometry_config.steps_per_episode)/guide.geometry_config.steps_per_episode)
            priors,transitions=menu_ranking(guide.policy,state,moves,rng,stochastic)
            path.extend(transitions)
            for node,prior in zip(nodes,priors):node.prior=float(prior)
        frontier.update((n.topology,n) for n in guide._children(nodes));frontier=guide._trim(frontier)
    canonical=sorted((repr(n.topology),hashlib.sha256(n.raw.tobytes()).hexdigest()) for n in env.cache.values())
    return path,dict(fast_scores=env.counts['fast_scores'],expansions=expansions,menus=menus,
        max_depth=max(n.depth for n in env.cache.values()),
        cache_sha256=hashlib.sha256(repr(canonical).encode()).hexdigest())


def geometry_outcome(case,env,guide,node,seed,output=None):
    key=(repr(node.topology),seed)
    if key in case['cache']:return case['cache'][key],True
    result=evaluate_sizes(env,env.state(node),guide.geometry_config,guide.annealing,16,time.perf_counter()+120,1.,seed)
    valid=result.layout is not None and check_layout(env.problem,result.layout).is_feasible
    cost=float(env.objective.measure(result.layout)[0]) if valid else None
    expected=min(guide.geometry_config.size_trials,1+2*result.units)+(guide.annealing.proposals if result.units else 0)
    record=dict(cost=cost,lp_calls=result.lp_calls,trials=result.trials,failures=result.failure_reasons,
        complete=result.trials==expected,full_lp=result.lp_calls==16,
        layout=result.layout.tolist() if valid else None)
    case['cache'][key]=record
    if output is not None:output(dict(group=case['group'],topology=asdict(node.topology),seed=seed,**record))
    return record,False


def collect(case,guide,rng,fast_limit,*,stochastic=True,output=None):
    env=CalibratedEnvironment(case['problem'],case['initial'],guide.geometry_config.extend_factor,guide.reference_model)
    env.set_baseline(case['baseline']);baseline=float(env.objective.measure(case['baseline'])[0])
    path,record=graph_rollout(env,guide,fast_limit,rng,stochastic=stochastic)
    shortlist=guide._shortlist(env,6);best=baseline;calls=hits=trials=0;complete=True;choices=[]
    for i,node in enumerate(shortlist,1):
        result,cached=geometry_outcome(case,env,guide,node,i*guide.geometry_config.steps_per_episode,output)
        calls+=0 if cached else result['lp_calls'];trials+=0 if cached else result['trials'];hits+=cached
        complete=complete and result['complete']
        if result['cost'] is not None:best=min(best,result['cost'])
        choices.append(repr(node.topology))
    reward=float(100*np.log(baseline/best))
    if path:path[-1].reward=reward
    record.update(reward=reward,baseline_cost=baseline,best_cost=best,new_lp_calls=calls,new_size_trials=trials,
        cached_evaluations=hits,complete=complete and len(shortlist)==6,shortlist=choices,rank_draws=len(path),
        graph_role='same_v032_children_frontier_and_parent_expansion')
    return path,0.,record

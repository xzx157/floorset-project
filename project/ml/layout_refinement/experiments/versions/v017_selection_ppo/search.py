"""Same raw graph and real best-layout objective in collection and deployment."""
from types import SimpleNamespace
import hashlib
import time
import numpy as np
from ..v010_soft_observation.policy import Policy as LegacyPolicy
from ..v013_calibrated_quality.search import GuidedTopologyRefiner,GuidedSearchConfig
from ..v013_calibrated_quality.environment import CalibratedEnvironment
from ..v013_calibrated_quality.objective import CalibratedObjective
from ..v003_topology_ppo.ecbl import Incompatible
from ..v002_fixed_rooms.checks import check_layout
from ..v016_work_control.engine import graph,size_pass,metrics
from .features import candidate_features


def candidate_seed(node,seed):
    return int.from_bytes(hashlib.sha256((repr(node.topology)+'|'+str(seed)).encode()).digest()[:4],'little')&0x7fffffff


def prepare(problem,initial,reference,geometry,annealing,seed,deadline,*,fast_limit=4096,timed=False):
    env=CalibratedEnvironment(problem,initial,geometry.extend_factor,reference)
    best,root=size_pass(env,env.legacy.initial,geometry,annealing,16,deadline,1.,0)
    if metrics(env.objective,initial)[0]<metrics(env.objective,best)[0]:best=initial.copy()
    env.set_baseline(best)
    guide=GuidedTopologyRefiner(SimpleNamespace(format=LegacyPolicy.format),reference,
        config=GuidedSearchConfig(use_prediction=False,use_policy=False),geometry_config=geometry,annealing=annealing)
    now=time.perf_counter();cutoff=now+.45*max(0,deadline-now) if timed else deadline
    graph_record=graph(env,guide,fast_limit,seed,cutoff)
    pool=[];seen=set()
    for node in sorted((n for n in env.cache.values() if n is not env.root),key=lambda n:n.raw_cost):
        key=np.round(node.raw,8).tobytes()
        if key not in seen:pool.append(node);seen.add(key)
        if len(pool)==128:break
    if len(pool)>24:
        # Preserve the raw top eight, then cover distinct geometric basins.
        xy=np.array([n.raw[:,:2].reshape(-1) for n in pool])/env.objective.scale
        chosen=list(range(8));distance=np.full(len(pool),np.inf)
        for i in chosen:distance=np.minimum(distance,np.mean((xy-xy[i])**2,axis=1))
        while len(chosen)<24:
            distance[chosen]=-1.;i=int(np.argmax(distance));chosen.append(i)
            distance=np.minimum(distance,np.mean((xy-xy[i])**2,axis=1))
        pool=[pool[i] for i in sorted(chosen)]
    return env,best,root,graph_record,pool


def solve(problem,initial,reference,geometry,annealing,policy,*,method='ppo',seed=0,fixed=True,seconds=10.,fast_limit=4096):
    if method not in ('ppo','raw','random'):raise ValueError('unknown shortlist method')
    started=time.perf_counter();cpu=time.process_time();deadline=started+(300. if fixed else seconds)
    layout=np.asarray(initial.layout,dtype=float).reshape(-1,4).copy()
    if not check_layout(problem,layout).is_feasible:raise ValueError('initial layout must be legal')
    objective=CalibratedObjective(problem,reference)
    def fallback(reason):
        return layout,dict(cost=metrics(objective,layout)[0],stop_reason=reason,passes=[],lp_calls=0,fast_scores=0,
            fixed_complete=False,seconds=time.perf_counter()-started,cpu_seconds=time.process_time()-cpu)
    if not len(layout) or problem.constraints[:,1].all() or seconds<=0:return fallback('zero_budget_or_immovable')
    try:env,best,root,g,pool=prepare(problem,layout,reference,geometry,annealing,seed,deadline,fast_limit=fast_limit,timed=not fixed)
    except Incompatible:return fallback('unrepresentable_initial')
    best_cost=metrics(objective,best)[0];baseline=best_cost;passes=[dict(root,role='initial')]
    if not pool:return best,dict(cost=best_cost,passes=passes,lp_calls=root['actual_lp'],fast_scores=g['fast_scores'],
        fixed_complete=False,seconds=time.perf_counter()-started,cpu_seconds=time.process_time()-cpu,graph=g)
    features=candidate_features(env,pool);raw=np.array([n.raw_cost for n in pool]);remaining=list(range(len(pool)))
    selected=[];rng=np.random.default_rng(seed);forecasts=[]
    while remaining and len(selected)<6 and time.perf_counter()<deadline:
        cap=16;slots=6-len(selected)
        if not fixed:
            observed=max(p['seconds'] for p in passes)
            available=deadline-time.perf_counter()
            cap=16 if available>=observed*1.25 else 8
            slots=max(1,min(slots,int(available/max(.02,observed*1.25))))
            if available<.05:break
        if not selected:position=remaining.index(0)
        elif method=='raw':position=0
        elif method=='random':position=int(rng.integers(len(remaining)))
        else:
            state,moves=policy.inputs(features[remaining],raw[remaining],best_cost,baseline,slots,cap,len(pool))
            _,logp,prob=policy.distribution(moves);position=int(np.argmax(logp))
            forecasts.append(dict(entropy=float(-(prob*logp).sum()),maximum_probability=float(prob.max()),remaining=len(remaining),cap=cap))
        index=remaining.pop(position);node=pool[index];selected.append(index)
        result,record=size_pass(env,env.state(node),geometry,annealing,cap,deadline,1.,candidate_seed(node,seed))
        passes.append(dict(record,role='finalist',index=index,depth=node.depth))
        if record['cost']<best_cost:best,best_cost=result,record['cost']
    return best,dict(method=method,cost=best_cost,passes=passes,selected=selected,forecasts=forecasts,graph=g,
        fast_scores=g['fast_scores'],lp_calls=sum(p['actual_lp'] for p in passes),size_trials=sum(p['trials'] for p in passes),
        fixed_complete=fixed and len(passes)==7 and all(p['actual_lp']==16 for p in passes) and g['fast_scores']==fast_limit,
        seconds=time.perf_counter()-started,cpu_seconds=time.process_time()-cpu,objective_id=objective.objective_id)

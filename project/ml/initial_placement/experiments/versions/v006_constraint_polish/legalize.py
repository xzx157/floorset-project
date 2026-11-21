"""Transformer-guided compiled geometry, conic legalization and checked output."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from .continuous import optimize
from .conic import repair
from .geometry import shared_shapes,group_tree,solver_flags,emit,valid_layout
from .kernels import LayoutQuality,greedy
from .contact_repair import repair_group_contacts
from .polish import boundary_polish,soft_contacts,close_boundary_mask

CALIBRATION=json.loads((Path(__file__).parent/'PROXY_CALIBRATION.json').read_text())


def snap_tree(rectangles,flags,tree):
    result=rectangles.copy()
    neighbors=[[] for _ in result]
    for i,j in tree.astype(int):neighbors[i].append(j);neighbors[j].append(i)
    visited=set()
    for root in sorted(range(len(result)),key=lambda i:(-int(flags[i,1]>0),i)):
        if root in visited:continue
        visited.add(root);queue=[root]
        for i in queue:
            for j in neighbors[i]:
                if j in visited:continue
                visited.add(j);queue.append(j)
                if flags[j,1]>0:continue
                a,b=result[i],result[j]
                residual=np.array([a[0]+a[2]-b[0],b[0]+b[2]-a[0],a[1]+a[3]-b[1],b[1]+b[3]-a[1]])
                choice=int(abs(residual).argmin())
                if abs(residual[choice])>1e-4:continue
                if choice==0:b[0]=a[0]+a[2]
                elif choice==1:b[0]=a[0]-b[2]
                elif choice==2:b[1]=a[1]+a[3]
                else:b[1]=a[1]-b[3]
                if b[0]<0 and b[0]>-1e-7:b[0]=0.
                if b[1]<0 and b[1]>-1e-7:b[1]=0.
    return result


def legalize(rectangles,areas,flags,known,directions,contacts,b2b,p2b,pins):
    began=time.perf_counter()
    rectangles,areas,flags,known,b2b,p2b,pins=[np.asarray(x,dtype=np.float64) for x in
                                          (rectangles,areas,flags,known,b2b,p2b,pins)]
    base,index,groups=shared_shapes(rectangles,areas,flags,known)
    scale=np.sqrt(areas.sum())
    shape_frozen=index<0
    physical_quality=LayoutQuality(areas,flags,b2b,p2b,pins)
    total_weight=physical_quality.weights.sum()+physical_quality.pin_weights.sum()
    reference=max(1e-6,CALIBRATION['wire_distance_coefficient']*total_weight*scale)
    physical_quality.wire_reference=reference
    quality=LayoutQuality(areas/scale**2,flags,b2b,p2b,pins/scale,reference/scale)
    projection_flags=solver_flags(flags,known)
    normalized=base/scale
    normalized_known=known/scale
    valid_edges=b2b[(b2b[:,0]>=0)&(b2b[:,0]<len(base))&(b2b[:,1]>=0)&(b2b[:,1]<len(base))&(b2b[:,2]>0)]
    valid_pins=p2b[(p2b[:,0]>=0)&(p2b[:,0]<len(pins))&(p2b[:,1]>=0)&(p2b[:,1]<len(base))&(p2b[:,2]>0)]
    tree=group_tree(normalized,flags,contacts)

    def finish(candidate,tree,strict):
        r=emit(candidate*scale,flags,known,shape_frozen,base)
        snapped=snap_tree(r,flags,tree)
        outputs=[x for x in [snapped,r] if valid_layout(x,areas,flags,known)]
        if outputs:return min(outputs,key=physical_quality)
        return None

    stages=[]
    def search(seed):
        started=time.perf_counter()
        raw,frame=optimize(normalized,index,projection_flags,normalized_known,valid_edges,valid_pins,
                           pins/scale,tree,reference/scale,1/CALIBRATION['fill_fraction'],seed)
        timing=dict(seed=seed,continuous_seconds=time.perf_counter()-started,repair_seconds=[])
        local_tree=group_tree(raw,flags,contacts)
        candidates=[]
        for contact_hard,boundary_hard in [(True,True),(False,True),(False,False)]:
            started=time.perf_counter()
            outputs=repair(raw,areas/scale**2,projection_flags,normalized_known,index,groups,local_tree,
                           directions,quality,contact_hard,boundary_hard)
            timing['repair_seconds'].append(dict(group=contact_hard,boundary=boundary_hard,seconds=time.perf_counter()-started,outputs=len(outputs)))
            valid_count=len(candidates)
            for iteration,candidate in enumerate(outputs):
                r=finish(candidate,local_tree,contact_hard)
                if r is not None:candidates.append((physical_quality(r),f'physics{seed}_group{int(contact_hard)}_boundary{int(boundary_hard)}_step{iteration}',r))
            if len(candidates)>valid_count:break
        stages.append(timing)
        return candidates

    unavoidable=int(np.sum(flags[:,4]!=projection_flags[:,4]))
    for members in physical_quality.groups[2]:
        shapes={('free',int(index[i])) if index[i]>=0 else ('fixed',*np.round(base[i,2:],4)) for i in members}
        unavoidable += max(0,len(shapes)-1)
    floor=np.exp(2*unavoidable/physical_quality.maximum)
    boundary_moves=reproject_trials=0
    refined=set()
    def refine(row):
        nonlocal boundary_moves,reproject_trials
        score,route,result=row
        repaired,repaired_score,count=repair_group_contacts(result,flags,scale,physical_quality,rounds=8)
        if repaired_score<score and valid_layout(repaired,areas,flags,known):
            result,score=repaired,repaired_score;route+='_contact_repair'
        polished,polished_score,boundary_moves=boundary_polish(result,areas,flags,known,physical_quality)
        if polished_score<score:result,score=polished,polished_score;route+='_boundary_polish'
        b_count,g_count=soft_contacts(result,flags)
        if b_count+g_count>int(np.sum(flags[:,4]!=projection_flags[:,4])):
            current=result/scale
            locked_tree=group_tree(current,flags,contacts)
            for tolerance in [.015,1e-6]:
                locks=close_boundary_mask(current,projection_flags,tolerance)
                improved=False
                for hard_contact in [True,False]:
                    reproject_trials+=1
                    outputs=repair(current,areas/scale**2,projection_flags,normalized_known,index,groups,locked_tree,
                                   directions,quality,hard_contact,False,rounds=2,locked_boundaries=locks)
                    for candidate in outputs:
                        r=finish(candidate,locked_tree,hard_contact)
                        if r is not None:
                            r,q,moves=boundary_polish(r,areas,flags,known,physical_quality,rounds=2)
                            if q<score-1e-8:result,score=r,q;improved=True
                    if improved:route+='_constraint_reproject';break
                if improved:break
        refined.add(id(result))
        return score,route,result

    candidates=search(0)
    if candidates:candidates.append(refine(min(candidates,key=lambda row:row[0])))
    if not candidates or min(row[0] for row in candidates)>1.15*floor:
        with ThreadPoolExecutor(max_workers=2) as pool:
            candidates.extend(row for result in pool.map(search,[17,41]) for row in result)
    if not candidates or min(row[0] for row in candidates)>1.5*floor:
        fallback=finish(greedy(normalized,flags),tree,False)
        if fallback is not None:candidates.append((physical_quality(fallback),'nonnegative_scanline',fallback))
    if not candidates:raise ValueError('No nonnegative hard-feasible placement')
    winner=min(candidates,key=lambda row:row[0])
    if id(winner[2]) not in refined:winner=refine(winner)
    score,route,result=winner
    diagnostics=dict(route=route,candidates=len(candidates),input_quality_proxy=score,
                     nonnegative=True,boundary_moves=boundary_moves,reproject_trials=reproject_trials,maximum_workers=2,starts=len(stages),stages=stages,seconds=time.perf_counter()-began,
                     continuous_optimizer='compiled analytic L-BFGS-B',legalizer='Clarabel SOC area cones')
    return [tuple(map(float,row)) for row in result],diagnostics

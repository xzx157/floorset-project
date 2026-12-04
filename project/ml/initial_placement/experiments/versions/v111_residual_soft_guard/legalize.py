"""Transformer-guided compiled geometry, conic legalization and checked output."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from project.ml.initial_placement.experiments.versions.v020_refined_reference.continuous import optimize
from project.ml.initial_placement.experiments.versions.v020_refined_reference.conic import repair
from project.ml.initial_placement.experiments.versions.v020_refined_reference.geometry import shared_shapes,group_tree,solver_flags,emit,valid_layout
from project.ml.initial_placement.experiments.versions.v020_refined_reference.kernels import LayoutQuality,greedy
from project.ml.initial_placement.experiments.versions.v020_refined_reference.contact_repair import repair_group_contacts

from project.ml.initial_placement.experiments.versions.v020_refined_reference.legalize import CALIBRATION
START_FACTOR=1.15
CONTACT_ROUNDS=8
PRIMARY_SEED=0
SECONDARY_SEEDS=(17,41)
DISABLE_QUALITY_RESTARTS=False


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
        if strict:r=snap_tree(r,flags,tree)
        if valid_layout(r,areas,flags,known):return r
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

    unavoidable=int(np.sum((flags[:,4]>0)&(projection_flags[:,4]==0)))
    for members in physical_quality.groups[2]:
        shapes={('free',int(index[i])) if index[i]>=0 else ('fixed',*np.round(base[i,2:],4)) for i in members}
        unavoidable += max(0,len(shapes)-1)
    floor=np.exp(2*unavoidable/physical_quality.maximum)
    candidates=search(PRIMARY_SEED)
    residual_soft=-1
    recover=not candidates
    if candidates:
        first_best=min(candidates,key=lambda row:row[0])
        residual_soft=SOFT_METRICS(first_best[2],physical_quality)[2]
        recover=max(0,residual_soft-unavoidable)/physical_quality.maximum>MAX_RESIDUAL_RATE or first_best[0]>START_FACTOR*floor
    if recover:
        with ThreadPoolExecutor(max_workers=2) as pool:
            candidates.extend(row for result in pool.map(search,SECONDARY_SEEDS) for row in result)
    fallback=finish(greedy(normalized,flags),tree,False)
    if fallback is not None:candidates.append((physical_quality(fallback),'nonnegative_scanline',fallback))
    if not candidates:raise ValueError('No nonnegative hard-feasible placement')
    score,route,result=min(candidates,key=lambda row:row[0])
    repaired,repaired_score,count=repair_group_contacts(result,flags,scale,physical_quality,rounds=CONTACT_ROUNDS)
    if repaired_score<score and valid_layout(repaired,areas,flags,known):
        result,score=repaired,repaired_score;route+='_contact_repair'
    diagnostics=dict(restart_soft_count=int(residual_soft),restart_unavoidable=int(unavoidable),restart_max_rate=MAX_RESIDUAL_RATE,restart_trigger=bool(recover),route=route,candidates=len(candidates),input_quality_proxy=score,
                     nonnegative=True,maximum_workers=2,starts=len(stages),stages=stages,seconds=time.perf_counter()-began,
                     continuous_optimizer='compiled analytic L-BFGS-B',legalizer='Clarabel SOC area cones')
    return [tuple(map(float,row)) for row in result],diagnostics

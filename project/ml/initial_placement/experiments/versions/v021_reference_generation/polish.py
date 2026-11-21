"""Warm-started fixed-shape QP with reference-independent quality safeguards."""

import math
import time
import numpy as np
from scipy import sparse
import clarabel
from .kernels import separation_pairs,group_components,LayoutQuality
from .topology import reduce_pairs
from .geometry import valid_layout
from .legalize import snap_tree


def primitives(r,q):
    low=r[:,:2].min(0);high=(r[:,:2]+r[:,2:]).max(0)
    distances=np.column_stack((r[:,0]-low[0],r[:,0]+r[:,2]-high[0],r[:,1]+r[:,3]-high[1],r[:,1]-low[1]))
    v=int(((abs(distances)>=1e-6)&q.boundary_mask).any(-1).sum())
    for members in q.groups[2]:v+=len({tuple(x) for x in np.round(r[members,2:],4)})-1
    for members in q.groups[3]:v+=group_components(r[members])-1
    return q.wire(r),float(np.prod(high-low)),v


def quality_bound(before,after,nsoft):
    w,a,v=before;ww,aa,vv=after
    if w==0 and ww>0:return float('inf')
    ratio=max(1.,ww/w if w else 1.,aa/a)
    return ratio*math.exp(2*(vv-v)/max(1,nsoft))


def contact_tree(r,q):
    tree=[];hard=[]
    for members in q.groups[3]:
        parent={int(i):int(i) for i in members}
        def root(i):
            while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
            return i
        candidates=[]
        for offset,i in enumerate(members):
            for j in members[offset+1:]:
                overlap=np.minimum(r[i,:2]+r[i,2:],r[j,:2]+r[j,2:])-np.maximum(r[i,:2],r[j,:2])
                touching=bool((overlap>=0).all() and (overlap>0).any())
                distance=float(np.linalg.norm(np.maximum(-overlap,0.)))
                candidates.append((not touching,distance,int(i),int(j)))
        for separate,distance,i,j in sorted(candidates):
            a,b=root(i),root(j)
            if a!=b:parent[a]=b;tree.append((i,j));hard.append(not separate)
    return np.asarray(tree,dtype=int).reshape(-1,2),hard


def polish(rectangles,areas,flags,known,b2b,p2b,pins,budget):
    started=time.perf_counter();deadline=started+budget
    areas,flags,known,b2b,p2b,pins=[np.asarray(x,dtype=np.float64) for x in (areas,flags,known,b2b,p2b,pins)]
    best=np.asarray(rectangles,dtype=float).copy()
    q=LayoutQuality(areas,flags,b2b,p2b,pins)
    scale=np.sqrt(areas.sum());q.wire_reference=max(1e-6,.29732468724250793*(q.weights.sum()+q.pin_weights.sum())*scale)
    original=primitives(best,q);accepted=0;bound=1.;mode=0
    for iteration in range(4):
        if budget <= 0:break
        before=primitives(best,q);penalty=(2.,.2,0.)[mode]
        r=best/scale;n=len(r);tree,hard=contact_tree(best,q)
        low=r[:,:2].min(0);high=(r[:,:2]+r[:,2:]).max(0)
        L,R,B,T=range(2*n,2*n+4)
        members=np.flatnonzero(flags[:,4]>0)
        slack={int(i):2*n+4+k for k,i in enumerate(members)}
        soft={k:2*n+4+len(members)+j for j,k in enumerate(np.flatnonzero(~np.array(hard,dtype=bool)))}
        size=2*n+4+len(members)+len(soft)
        matrix=np.eye(size)*1e-5;linear=np.zeros(size)
        initial=np.zeros(size);initial[:2*n]=r[:,:2].T.reshape(-1);initial[[L,R,B,T]]=[low[0],high[0],low[1],high[1]]
        linear-=1e-5*initial
        linear[[L,R,B,T]]+=np.array([-.5*(high[1]-low[1]),.5*(high[1]-low[1]),-.5*(high[0]-low[0]),.5*(high[0]-low[0])])
        rows=[];cols=[];values=[];lower=[];upper=[]
        def row(terms,lo,hi):
            k=len(lower)
            for c,v in terms.items():rows.append(k);cols.append(int(c));values.append(float(v))
            lower.append(lo);upper.append(hi)
        row({L:1.},0.,np.inf);row({B:1.},0.,np.inf)
        for i in range(n):
            for axis,lo,hi in [(0,L,R),(1,B,T)]:
                k=i+axis*n
                row({k:1.,lo:-1.},0.,np.inf);row({k:1.,hi:-1.},-np.inf,-r[i,axis+2])
                if flags[i,1]>0:row({k:1.},known[i,axis]/scale,known[i,axis]/scale)
                else:row({k:1.},max(0.,r[i,axis]-.04),r[i,axis]+.04)
            if i in slack:
                s=slack[i];linear[s]+=penalty
                for bit,terms,target in [(1,{i:1.,L:-1.},0.),(2,{i:1.,R:-1.},-r[i,2]),
                                         (4,{i+n:1.,T:-1.},-r[i,3]),(8,{i+n:1.,B:-1.},0.)]:
                    if int(flags[i,4])&bit:
                        row(terms|{s:-1.},-np.inf,target)
                        row({c:-v for c,v in terms.items()}|{s:-1.},-np.inf,-target)
                        initial[s]=max(initial[s],abs(sum(initial[c]*v for c,v in terms.items())-target))
        i,j,choices=separation_pairs(r,flags,np.zeros((n,n,4)),True,False,False)
        required=reduce_pairs(n,i,j,choices)
        if required is None:break
        for a,b,c in zip(i[required],j[required],choices[required]):
            a,b=(a,b) if c in (0,2) else (b,a);axis=int(c>=2)
            row({int(a+axis*n):1.,int(b+axis*n):-1.},-np.inf,-r[a,2+axis])
        for k,((i,j),fixed) in enumerate(zip(tree,hard)):
            gaps=np.array([r[j,0]-r[i,0]-r[i,2],r[i,0]-r[j,0]-r[j,2],r[j,1]-r[i,1]-r[i,3],r[i,1]-r[j,1]-r[j,3]])
            c=int(abs(gaps).argmin()) if fixed else int(gaps.argmax())
            a,b=(i,j) if c in (0,2) else (j,i);axis=int(c>=2);tangent=1-axis
            terms={int(a+axis*n):1.,int(b+axis*n):-1.}
            if fixed:row(terms,-r[a,2+axis],-r[a,2+axis])
            else:
                for col,value in terms.items():linear[col]-=penalty*value
            overlap=min(r[i,tangent]+r[i,2+tangent],r[j,tangent]+r[j,2+tangent])-max(r[i,tangent],r[j,tangent])
            margin=min(max(overlap,0.)/2,.01*min(r[i,2+tangent],r[j,2+tangent])) if fixed else .001*min(r[i,2+tangent],r[j,2+tangent])
            if not fixed:linear[soft[k]]+=penalty
            for a,b in [(i,j),(j,i)]:
                terms={int(b+tangent*n):1.,int(a+tangent*n):-1.}
                if not fixed:terms[soft[k]]=-1.
                row(terms,-np.inf,r[a,2+tangent]-margin)
                if not fixed:initial[soft[k]]=max(initial[soft[k]],r[b,tangent]-r[a,tangent]-r[a,2+tangent]+margin)
            if not fixed:row({soft[k]:1.},0.,np.inf)
        coefficient=.5*scale/q.wire_reference;centers=r[:,:2]+r[:,2:]/2
        for axis in (0,1):
            i,j=q.first,q.second;a,b=i+axis*n,j+axis*n
            weight=coefficient*q.weights/np.maximum(abs(centers[i,axis]-centers[j,axis]),.005)
            for x,y,v in [(a,a,weight),(b,b,weight),(a,b,-weight),(b,a,-weight)]:np.add.at(matrix,(x,y),v)
            constant=(r[i,2+axis]-r[j,2+axis])/2
            np.add.at(linear,a,weight*constant);np.add.at(linear,b,-weight*constant)
            i=q.pin_modules;constant=r[i,2+axis]/2-q.pin_coordinates[:,axis]/scale
            weight=coefficient*q.pin_weights/np.maximum(abs(r[i,axis]+constant),.005)
            np.add.at(matrix,(i+axis*n,i+axis*n),weight);np.add.at(linear,i+axis*n,weight*constant)
        a=sparse.csc_matrix((values,(rows,cols)),shape=(len(lower),size))
        lo,hi=np.array(lower),np.array(upper)
        equal=np.isfinite(lo)&np.isfinite(hi)&(abs(hi-lo)<1e-14)
        up=np.isfinite(hi)&~equal;down=np.isfinite(lo)&~equal
        blocks=[];targets=[];cones=[]
        if equal.any():
            blocks.append(a[equal]);targets.append(hi[equal]);cones.append(clarabel.ZeroConeT(int(equal.sum())))
        if up.any():
            blocks.append(a[up]);targets.append(hi[up]);cones.append(clarabel.NonnegativeConeT(int(up.sum())))
        if down.any():
            blocks.append(-a[down]);targets.append(-lo[down]);cones.append(clarabel.NonnegativeConeT(int(down.sum())))
        settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_iter=80
        settings.tol_feas=1e-10;settings.tol_gap_abs=1e-10;settings.tol_gap_rel=1e-10;settings.time_limit=.5
        solver=clarabel.DefaultSolver(sparse.csc_matrix(np.triu(matrix)),linear,sparse.vstack(blocks,format='csc'),
            np.concatenate(targets),cones,settings)
        solution=solver.solve()
        if str(solution.status) not in ('Solved','AlmostSolved'):break
        if solution.x is None or not np.isfinite(solution.x).all():break
        candidate=best.copy();candidate[:,:2]=np.maximum(0.,np.round(np.asarray(solution.x[:2*n]).reshape(2,n).T*scale/(2.**-24))*(2.**-24))
        candidate[flags[:,1]>0]=known[flags[:,1]>0]
        options=[candidate,snap_tree(candidate,flags,tree)]
        winner=None;winning=1.
        for option in options:
            if not valid_layout(option,areas,flags,known):continue
            after=primitives(option,q);value=quality_bound(before,after,q.maximum)
            pareto=value<=1. and (after[0]<before[0]-1e-10 or after[1]<before[1]-1e-8 or after[2]<before[2])
            if (value<1.-1e-9 or pareto) and value<=winning:winner=option;winning=value
        if winner is None:
            mode+=1
            if mode>=3:break
            continue
        best=winner;accepted+=1;bound=quality_bound(original,primitives(best,q),q.maximum)
    return [tuple(map(float,x)) for x in best],dict(accepted=accepted,quality_multiplier_bound=bound,
            original_primitives=original,final_primitives=primitives(best,q),seconds=time.perf_counter()-started,budget=budget,budget_scope="Legacy nominal budget; at most four accurate conic QPs, each with 0.5-second native safety cap")

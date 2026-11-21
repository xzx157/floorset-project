"""Joint position/shape legalization with convex, exact area-tolerance cones."""

import numpy as np
from scipy import sparse
import clarabel
import time
from numba import njit

from .kernels import separation_pairs,greedy
from .topology import reduce_pairs


@njit(nogil=True,cache=False)
def accumulate_wire(matrix,linear,indptr,indices,values,coefficients,offsets):
    for row in range(len(coefficients)):
        weight=coefficients[row]
        for a in range(indptr[row],indptr[row+1]):
            i=indices[a];value=values[a]
            linear[i]+=weight*value*offsets[row]
            for b in range(indptr[row],indptr[row+1]):
                matrix[i,indices[b]]+=weight*value*values[b]


def warmup():
    accumulate_wire(np.zeros((2,2)),np.zeros(2),np.array([0,2],dtype=np.int32),
                    np.array([0,1],dtype=np.int32),np.array([1.,-1.]),np.array([1.]),np.array([0.]))


def repair(rectangles, areas, flags, known, shape_index, groups, tree, directions,
           quality, contact_hard=True, boundary_hard=True, rounds=3, recovery=False,locked_boundaries=None,deadline=float('inf')):
    if time.perf_counter()>=deadline:return []
    current=rectangles.copy()
    n,k=len(current),len(groups)
    locks=(flags[:,4].astype(int) if boundary_hard else np.zeros(n,dtype=int)) if locked_boundaries is None else np.asarray(locked_boundaries,dtype=int)
    locks=locks&flags[:,4].astype(int)
    L,B,W,H=range(2*n+2*k,2*n+2*k+4)
    soft_members=np.flatnonzero(flags[:,4].astype(int)&~locks)
    slack_index={int(i):H+1+j for j,i in enumerate(soft_members)}
    size=H+1+len(soft_members)
    topology_flags=flags.copy();topology_flags[:,4]=locks
    # Form center and connectivity operators once, without per-edge Python loops.
    center_rows=np.arange(2*n).tolist();center_cols=np.arange(2*n).tolist();center_values=[1.]*(2*n)
    fixed_offsets=np.zeros(2*n)
    for i in range(n):
        for axis in (0,1):
            if shape_index[i]>=0:
                center_rows.append(i+axis*n);center_cols.append(2*n+2*shape_index[i]+axis);center_values.append(.5)
            else:fixed_offsets[i+axis*n]=current[i,2+axis]/2
    center_jac=sparse.csc_matrix((center_values,(center_rows,center_cols)),shape=(2*n,size))
    e=len(quality.first);f=len(quality.pin_modules)
    rows=np.r_[np.arange(e),np.arange(e),e+np.arange(e),e+np.arange(e),2*e+np.arange(f),2*e+f+np.arange(f)]
    cols=np.r_[quality.first,quality.second,n+quality.first,n+quality.second,quality.pin_modules,n+quality.pin_modules]
    vals=np.r_[np.ones(e),-np.ones(e),np.ones(e),-np.ones(e),np.ones(f),np.ones(f)]
    incidence=sparse.csc_matrix((vals,(rows,cols)),shape=(2*e+2*f,2*n))
    pin_offsets=np.r_[np.zeros(2*e),quality.pin_coordinates[:,0],quality.pin_coordinates[:,1]]
    edge_weights=np.r_[quality.weights,quality.weights,quality.pin_weights,quality.pin_weights]
    jac=(incidence@center_jac).tocsr()
    constant_offsets=np.asarray(incidence@fixed_offsets).reshape(-1)-pin_offsets
    candidates=[]
    for iteration in range(rounds):
        if time.perf_counter()>=deadline:return candidates
        eq=[];ineq=[];cones=[]

        def row(terms,target,equality=False):
            (eq if equality else ineq).append((terms,float(target)))

        def dimension(terms,i,axis,coefficient=1.):
            g=shape_index[i]
            if g>=0:
                col=2*n+2*g+axis
                terms[col]=terms.get(col,0.)+coefficient
                return 0.
            return coefficient*current[i,2+axis]

        matrix=np.eye(size)*1e-6
        linear=np.zeros(size)
        high=(current[:,:2]+current[:,2:]).max(0)
        low=current[:,:2].min(0)
        linear[W]=.5*max(high[1]-low[1],.1)/quality.area
        linear[H]=.5*max(high[0]-low[0],.1)/quality.area
        linear[L]=-linear[W];linear[B]=-linear[H]
        center=current[:,:2]+current[:,2:]/2

        def prefer(terms,target,weight):
            ids=list(terms);v=np.array(list(terms.values()))
            matrix[np.ix_(ids,ids)] += 2*weight*np.outer(v,v)
            linear[ids] -= 2*weight*target*v

        row({L:-1.},0.);row({B:-1.},0.)
        for i in range(n):
            for axis,frame in [(0,W),(1,H)]:
                p=i+axis*n
                row({p:-1.,L if axis==0 else B:1.},0.)
                terms={p:1.,frame:-1.};constant=dimension(terms,i,axis)
                row(terms,-constant)
                if flags[i,1]>0:row({p:1.},known[i,axis],True)
                terms={p:1.};constant=dimension(terms,i,axis,.5)
                prefer(terms,center[i,axis]-constant,.0001)
            code=int(flags[i,4])
            for bit,axis,upper in [(1,0,False),(2,0,True),(4,1,True),(8,1,False)]:
                if not code&bit:continue
                terms={i+axis*n:1.,L if axis==0 else B:-1.};constant=0.
                if upper:
                    del terms[L if axis==0 else B]
                    terms[W if axis==0 else H]=-1.
                    constant=dimension(terms,i,axis)
                if locks[i]&bit:row(terms,-constant,True)
                else:
                    slack=slack_index[i]
                    row(dict(terms)|{slack:-1.},-constant)
                    row({key:-value for key,value in terms.items()}|{slack:-1.},constant)
            if i in slack_index:linear[slack_index[i]]+=4.
        witness=greedy(current,flags) if recovery else current
        pair=separation_pairs(witness,topology_flags,directions,True,bool(locks.any()),False)
        if pair is None:return candidates
        ii,jj,choices=pair
        required=reduce_pairs(n,ii,jj,choices)
        if required is None:return candidates
        tree_set={tuple(map(int,x)) for x in tree}
        for i,j,choice,necessary in zip(ii,jj,choices,required):
            contact=(int(i),int(j)) in tree_set
            if contact_hard and contact and not necessary:return candidates
            if not necessary and not contact:continue
            first,second=(i,j) if choice in (0,2) else (j,i)
            axis=int(choice>=2)
            terms={int(first+axis*n):1.,int(second+axis*n):-1.}
            constant=dimension(terms,first,axis)
            if necessary:row(terms,-constant)
            if contact:
                if contact_hard:
                    row(terms,-constant,True)
                    tangent=1-axis
                    margin=.002*min(current[i,2+tangent],current[j,2+tangent])
                    for a,b in [(i,j),(j,i)]:
                        terms={int(b+tangent*n):1.,int(a+tangent*n):-1.}
                        constant=dimension(terms,a,tangent,-1.)
                        row(terms,-margin-constant)
                else:
                    # Non-overlap already makes the oriented gap nonnegative.
                    # Its linear penalty can attain exact contact at finite weight.
                    for col,value in terms.items():linear[col]-=2.*value
        # The sparse distance Jacobian is invariant within this repair.
        differences=np.asarray(incidence@center.T.reshape(-1)).reshape(-1)-pin_offsets
        coefficients=.5*edge_weights/max(quality.wire_reference,1e-8)/np.maximum(abs(differences),.005)
        if len(coefficients):
            accumulate_wire(matrix,linear,jac.indptr,jac.indices,jac.data,coefficients,constant_offsets)
        p=sparse.csc_matrix(matrix)
        entries=[];targets=[]
        for rows,cone in [(eq,clarabel.ZeroConeT(len(eq))),(ineq,clarabel.NonnegativeConeT(len(ineq)))]:
            if rows:
                entries.extend(rows);targets.extend(target for terms,target in rows);cones.append(cone)
        for g,members in enumerate(groups):
            wi,hi=2*n+2*g,2*n+2*g+1
            lower=float(np.max(.99004*areas[members]));upper=float(np.min(1.00996*areas[members]))
            if lower>upper:return candidates
            # ||(w-h,2 sqrt(Amin))|| <= w+h.
            entries.extend([({wi:-1.,hi:-1.},0.),({wi:-1.,hi:1.},0.),({},2*np.sqrt(lower))])
            targets.extend([0.,0.,2*np.sqrt(lower)]);cones.append(clarabel.SecondOrderConeT(3))
            ratio=current[members[0],2]/current[members[0],3]
            # Weighted ellipse bounds product above by Amax (AM-GM).
            entries.extend([({},np.sqrt(2*upper)),({wi:-1/np.sqrt(ratio)},0.),({hi:-np.sqrt(ratio)},0.)])
            targets.extend([np.sqrt(2*upper),0.,0.]);cones.append(clarabel.SecondOrderConeT(3))
        ar=[];ac=[];av=[]
        for r,(terms,target) in enumerate(entries):
            for col,value in terms.items():ar.append(r);ac.append(col);av.append(value)
        a=sparse.csc_matrix((av,(ar,ac)),shape=(len(entries),size))
        settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_iter=60
        settings.time_limit=max(.002,min(.20+.004*n,deadline-time.perf_counter()))
        settings.tol_gap_abs=1e-9;settings.tol_feas=1e-10;settings.tol_gap_rel=1e-9
        solver=clarabel.DefaultSolver(sparse.triu(p).tocsc(),linear,a,np.array(targets),cones,settings)
        solution=solver.solve()
        status=str(solution.status)
        if status not in ('Solved','AlmostSolved','MaxTime','MaxIterations'):
            if not recovery and not contact_hard and not locks.any():
                candidates.extend(repair(current,areas,flags,known,shape_index,groups,tree,directions,
                                         quality,contact_hard,boundary_hard,rounds-iteration,True,locks,deadline))
            return candidates
        x=np.asarray(solution.x)
        if x.shape!=(size,) or not np.isfinite(x).all():return candidates
        candidate=current.copy();candidate[:,:2]=x[:2*n].reshape(2,n).T
        for g,members in enumerate(groups):candidate[members,2:]=x[2*n+2*g:2*n+2*g+2]
        candidate[flags[:,1]>0]=known[flags[:,1]>0]
        candidates.append(candidate.copy())
        if status in ('MaxTime','MaxIterations'):break
        current=candidate
    return candidates

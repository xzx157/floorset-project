"""Joint position/shape legalization with convex, exact area-tolerance cones."""

import numpy as np
from scipy import sparse
import clarabel

from ..v020_refined_reference.kernels import separation_pairs,greedy
from ..v052_compiled_geometry.kernels import reduce_pairs


def repair(rectangles, areas, flags, known, shape_index, groups, tree, directions,
           quality, contact_hard=True, boundary_hard=True, rounds=2, recovery=False):
    current=rectangles.copy()
    n,k=len(current),len(groups)
    size=2*n+2*k+2
    W,H=size-2,size-1
    # Form center and connectivity operators once, without per-edge Python loops.
    movable = np.flatnonzero(shape_index >= 0)
    fixed = np.flatnonzero(shape_index < 0)
    identity = np.arange(2*n)
    width_columns = 2*n + 2*shape_index[movable]
    center_rows = np.concatenate((identity, movable, n + movable))
    center_cols = np.concatenate((identity, width_columns, width_columns + 1))
    center_values = np.concatenate((np.ones(2*n), np.full(2*len(movable), .5)))
    fixed_offsets = np.zeros(2*n)
    fixed_offsets[fixed] = current[fixed, 2] / 2
    fixed_offsets[n + fixed] = current[fixed, 3] / 2
    center_jac=sparse.csc_matrix((center_values,(center_rows,center_cols)),shape=(2*n,size))
    e=len(quality.first);f=len(quality.pin_modules)
    rows=np.r_[np.arange(e),np.arange(e),e+np.arange(e),e+np.arange(e),2*e+np.arange(f),2*e+f+np.arange(f)]
    cols=np.r_[quality.first,quality.second,n+quality.first,n+quality.second,quality.pin_modules,n+quality.pin_modules]
    vals=np.r_[np.ones(e),-np.ones(e),np.ones(e),-np.ones(e),np.ones(f),np.ones(f)]
    incidence=sparse.csc_matrix((vals,(rows,cols)),shape=(2*e+2*f,2*n))
    pin_offsets=np.r_[np.zeros(2*e),quality.pin_coordinates[:,0],quality.pin_coordinates[:,1]]
    edge_weights=np.r_[quality.weights,quality.weights,quality.pin_weights,quality.pin_weights]
    jac=incidence@center_jac
    constant_offsets=np.asarray(incidence@fixed_offsets).reshape(-1)-pin_offsets
    candidates=[]
    for iteration in range(rounds):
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
        linear[W]=.5*max(high[1],.1)/quality.area
        linear[H]=.5*max(high[0],.1)/quality.area
        center=current[:,:2]+current[:,2:]/2

        def prefer(terms,target,weight):
            # Each dictionary has distinct columns and at most a few terms.
            # Preserve the multiply order of the old outer product and bias.
            scale = 2 * weight
            bias = scale * float(target)
            for i, a in terms.items():
                linear[i] -= bias * a
                for j, b in terms.items():
                    matrix[i, j] += scale * (a * b)

        for i in range(n):
            for axis,frame in [(0,W),(1,H)]:
                p=i+axis*n
                row({p:-1.},0.)
                terms={p:1.,frame:-1.};constant=dimension(terms,i,axis)
                row(terms,-constant)
                if flags[i,1]>0:row({p:1.},known[i,axis],True)
                terms={p:1.};constant=dimension(terms,i,axis,.5)
                prefer(terms,center[i,axis]-constant,.0001)
            code=int(flags[i,4])
            for bit,axis,upper in [(1,0,False),(2,0,True),(4,1,True),(8,1,False)]:
                if not code&bit:continue
                terms={i+axis*n:1.};constant=0.
                if upper:
                    terms[W if axis==0 else H]=-1.
                    constant=dimension(terms,i,axis)
                if boundary_hard:row(terms,-constant,True)
                else:prefer(terms,-constant,12.)
        witness=greedy(current,flags) if recovery else current
        pair=separation_pairs(witness,flags,directions,True,boundary_hard,False)
        if pair is None:return candidates
        ii,jj,choices=pair
        required=reduce_pairs(n,ii,jj,choices)
        if required is None:return candidates
        tree_set={tuple(map(int,x)) for x in tree}
        # The discarded pairs only performed an integer set lookup and continue.
        # Pre-filter them in original order without changing any affine rows.
        contact_mask=np.zeros((n,n),dtype=bool)
        if len(tree):
            endpoints=tree.astype(np.int64)
            contact_mask[endpoints[:,0],endpoints[:,1]]=True
        active=required | contact_mask[ii,jj]
        for i,j,choice,necessary in zip(ii[active],jj[active],choices[active],required[active]):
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
                else:prefer(terms,-constant,8.)
        # The sparse distance Jacobian is invariant within this repair.
        differences=np.asarray(incidence@center.T.reshape(-1)).reshape(-1)-pin_offsets
        coefficients=.5*edge_weights/max(quality.wire_reference,1e-8)/np.maximum(abs(differences),.005)
        p=sparse.csc_matrix(matrix)
        if len(coefficients):
            p=p+jac.T@sparse.diags(coefficients)@jac
            linear += np.asarray(jac.T@(coefficients*constant_offsets)).reshape(-1)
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
        settings.tol_gap_abs=1e-9;settings.tol_feas=1e-9;settings.tol_gap_rel=1e-9
        solver=clarabel.DefaultSolver(sparse.triu(p).tocsc(),linear,a,np.array(targets),cones,settings)
        solution=solver.solve()
        if str(solution.status) not in ('Solved','AlmostSolved'):
            if not recovery and not contact_hard and not boundary_hard:
                candidates.extend(repair(current,areas,flags,known,shape_index,groups,tree,directions,
                                         quality,contact_hard,boundary_hard,rounds-iteration,True))
            return candidates
        x=np.asarray(solution.x)
        candidate=current.copy();candidate[:,:2]=x[:2*n].reshape(2,n).T
        for g,members in enumerate(groups):candidate[members,2:]=x[2*n+2*g:2*n+2*g+2]
        candidate[flags[:,1]>0]=known[flags[:,1]>0]
        candidates.append(candidate.copy())
        current=candidate
    return candidates

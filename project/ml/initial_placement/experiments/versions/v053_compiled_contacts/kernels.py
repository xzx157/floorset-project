"""Exact-order graph/contact/scatter kernels; original floating precision."""
import numpy as np
from numba import njit
from ..v052_compiled_geometry.kernels import reduce_pairs, group_components, valid_layout, _valid


@njit(nogil=True,cache=False)
def _mst(first,second,separate,distance,n):
    candidates=[(bool(separate[k]),float(distance[k]),int(first[k]),int(second[k])) for k in range(len(first))]
    candidates.sort()
    parent=np.arange(n)
    tree=np.empty((max(0,n-1),2),dtype=np.int64)
    hard=np.empty(max(0,n-1),dtype=np.bool_)
    size=0
    for apart,_,i,j in candidates:
        a,b=i,j
        while parent[a]!=a:
            parent[a]=parent[parent[a]];a=parent[a]
        while parent[b]!=b:
            parent[b]=parent[parent[b]];b=parent[b]
        if a!=b:
            parent[a]=b
            tree[size,0]=i;tree[size,1]=j;hard[size]=not apart
            size+=1
    return tree[:size],hard[:size]


def contact_tree(r,q):
    trees=[];hard=[]
    for members in q.groups[3]:
        i,j=np.triu_indices(len(members),1)
        first,second=members[i],members[j]
        overlap=np.minimum(r[first,:2]+r[first,2:],r[second,:2]+r[second,2:])-np.maximum(r[first,:2],r[second,:2])
        touching=(overlap>=0).all(-1)&(overlap>0).any(-1)
        distance=np.linalg.norm(np.maximum(-overlap,0.),axis=1)
        tree,joined=_mst(first,second,~touching,distance,len(r))
        trees.extend(tree.tolist());hard.extend(joined.tolist())
    return np.asarray(trees,dtype=int).reshape(-1,2),hard


@njit(nogil=True,cache=False)
def _prim(scores,members):
    reached=np.zeros(len(members),dtype=np.bool_)
    reached[0]=True
    tree=np.empty((max(0,len(members)-1),2),dtype=np.float64)
    for k in range(len(tree)):
        best=np.inf;ia=-1;ib=-1
        for a in range(len(members)):
            if not reached[a]:continue
            for b in range(len(members)):
                if reached[b]:continue
                value=scores[a,b]
                if value<best or (value==best and (ia<0 or members[a]<members[ia] or (members[a]==members[ia] and members[b]<members[ib]))):
                    best=value;ia=a;ib=b
        i,j=members[ia],members[ib]
        tree[k,0]=min(i,j);tree[k,1]=max(i,j)
        reached[ib]=True
    return tree


def group_tree(r,flags,contacts):
    centers=r[:,:2]+r[:,2:]/2
    trees=[]
    for gid in np.unique(flags[:,3]):
        if gid<=0:continue
        members=np.flatnonzero(flags[:,3]==gid)
        delta=centers[members,None,:]-centers[None,members,:]
        extent=(r[members,None,2:]+r[None,members,2:])/2
        scores=np.linalg.norm(np.maximum(abs(delta)-extent,0.),axis=2)+.005*np.linalg.norm(delta,axis=2)-.0002*contacts[np.ix_(members,members)]
        trees.extend(_prim(scores,members).tolist())
    return np.asarray(trees,dtype=np.float64).reshape(-1,2)


@njit(nogil=True,cache=False)
def _scatter_vector(target,indices,values):
    for k in range(len(indices)):
        target[indices[k]]+=values[k]


@njit(nogil=True,cache=False)
def _scatter_matrix(target,first,second,values):
    for k in range(len(first)):
        target[first[k],second[k]]+=values[k]


def scatter_add(target,indices,values):
    if isinstance(indices,tuple):
        _scatter_matrix(target,indices[0],indices[1],values)
    else:
        _scatter_vector(target,indices,values)


def warmup():
    from ..v052_compiled_geometry.kernels import warmup as graphs
    graphs()
    r=np.array([[0.,0.,1.,1.],[1.,0.,1.,1.]])
    f=np.zeros((2,5));f[:,3]=1
    group_tree(r,f,np.zeros((2,2)))
    class Q: groups={3:[np.array([0,1])]}
    contact_tree(r,Q())
    i=np.array([0,1],dtype=np.int64);v=np.ones(2)
    _scatter_vector(np.zeros(2),i,v)
    _scatter_matrix(np.zeros((2,2)),i,i,v)
    # ProblemInput protects its arrays; compile those signatures before solve.
    for dtype in (np.float64,np.int64):
        for readonly in (False,True):
            a=np.ones(2);flags=np.zeros((2,5),dtype=dtype);known=r.copy()
            if readonly:
                a.setflags(write=False);flags.setflags(write=False);known.setflags(write=False)
            _valid(r,a,flags,known)

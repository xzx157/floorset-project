"""Input-only shared shapes and nonnegative hard-feasibility checks."""

import numpy as np


def shared_shapes(rectangles, areas, flags, known):
    r = rectangles.copy()
    rigid = (flags[:,:2]>0).any(-1)
    anchored = flags[:,1]>0
    r[rigid,2:] = known[rigid,2:]
    r[anchored] = known[anchored]
    if (r[anchored,:2]<0).any():
        raise ValueError('Negative preplaced coordinates conflict with official Q19')
    centers = r[:,:2]+r[:,2:]/2
    index = np.full(len(r),-1,dtype=np.int64)
    groups=[]
    assigned=rigid.copy()

    def assign(members):
        lo=np.max(.99003*areas[members]);hi=np.min(1.00997*areas[members])
        area=np.clip(np.mean(areas[members]),lo,hi)
        ratio=np.exp(np.mean(np.log(r[members,2]/r[members,3])))
        shape=np.sqrt(area*np.array([ratio,1/ratio]))
        r[members,2:]=shape
        index[members]=len(groups)
        groups.append(np.array(members,dtype=np.int64))
        assigned[members]=True

    for gid in np.unique(flags[:,2]):
        if gid<=0:continue
        members=np.flatnonzero(flags[:,2]==gid)
        fixed=members[rigid[members]]
        free=members[~rigid[members]]
        for i in free:
            eligible=[j for j in fixed if abs(known[j,2:].prod()/areas[i]-1)<=.01-1e-10]
            if eligible:
                j=min(eligible,key=lambda j:abs(np.log(known[j,2]/known[j,3])-np.log(r[i,2]/r[i,3])))
                r[i,2:]=known[j,2:];assigned[i]=True
        remaining=sorted(members[~assigned[members]],key=lambda i:areas[i])
        cluster=[];lo=0.;hi=np.inf
        for i in remaining:
            lower,upper=.99003*areas[i],1.00997*areas[i]
            if cluster and max(lo,lower)>min(hi,upper):
                assign(cluster);cluster=[];lo=0.;hi=np.inf
            cluster.append(int(i));lo=max(lo,lower);hi=min(hi,upper)
        if cluster:assign(cluster)
    for i in np.flatnonzero(~assigned):assign([int(i)])
    r[:,:2]=centers-r[:,2:]/2
    r[anchored]=known[anchored]
    return r,index,groups


def group_tree(rectangles, flags, contacts):
    centers=rectangles[:,:2]+rectangles[:,2:]/2
    tree=[]
    for gid in np.unique(flags[:,3]):
        if gid<=0:continue
        members=np.flatnonzero(flags[:,3]==gid).tolist()
        reached={members[0]}
        while len(reached)<len(members):
            _,i,j=min((np.linalg.norm(np.maximum(abs(centers[i]-centers[j])-(rectangles[i,2:]+rectangles[j,2:])/2,0.))+.005*np.linalg.norm(centers[i]-centers[j])-.0002*contacts[i,j],i,j)
                       for i in reached for j in members if j not in reached)
            tree.append((min(i,j),max(i,j)));reached.add(j)
    return np.asarray(tree,dtype=np.float64).reshape(-1,2)


def solver_flags(flags, known):
    result=flags.copy()
    anchored=flags[:,1]>0
    if not anchored.any():return result
    low=known[anchored,:2].min(0)
    high=(known[anchored,:2]+known[anchored,2:]).max(0)
    for i in np.flatnonzero(anchored):
        x,y,w,h=known[i];code=int(flags[i,4])
        for bit,impossible in [(1,x>low[0]+1e-6),(8,y>low[1]+1e-6),
                               (2,x+w<high[0]-1e-6),(4,y+h<high[1]-1e-6)]:
            if impossible:code &= ~bit
        result[i,4]=code
    return result


def emit(rectangles, flags, known, frozen, physical_base):
    result=rectangles.copy()
    quantum=2.**-24
    result=np.round(result/quantum)*quantum
    result[:,:2]=np.maximum(result[:,:2],0.)
    result[frozen,2:]=physical_base[frozen,2:]
    rigid=(flags[:,:2]>0).any(-1)
    result[rigid,2:]=known[rigid,2:]
    result[flags[:,1]>0]=known[flags[:,1]>0]
    return result


def valid_layout(rectangles, areas, flags, known):
    r=np.asarray(rectangles)
    if r.shape!=(len(areas),4) or not np.isfinite(r).all() or (r[:,2:]<=0).any() or (r[:,:2]<0).any():return False
    overlap=np.minimum(r[:,None,:2]+r[:,None,2:],r[None,:,:2]+r[None,:,2:])-np.maximum(r[:,None,:2],r[None,:,:2])
    if np.triu((overlap>1e-6).all(-1),1).any():return False
    rigid=(flags[:,:2]>0).any(-1)
    if (abs(r[~rigid,2:].prod(-1)/areas[~rigid]-1)>.01).any():return False
    return np.array_equal(r[rigid,2:],known[rigid,2:]) and np.array_equal(r[flags[:,1]>0],known[flags[:,1]>0])

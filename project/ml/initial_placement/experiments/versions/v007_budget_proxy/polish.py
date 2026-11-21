"""Checked, exact-coordinate boundary and contact-component translations."""

import numpy as np
import time
from .contact_repair import connected_components
from .geometry import valid_layout
from .kernels import group_components


def soft_contacts(rectangles,flags):
    low=rectangles[:,:2].min(0);high=(rectangles[:,:2]+rectangles[:,2:]).max(0)
    distances=np.column_stack((rectangles[:,0]-low[0],high[0]-rectangles[:,0]-rectangles[:,2],
                               high[1]-rectangles[:,1]-rectangles[:,3],rectangles[:,1]-low[1]))
    mask=(flags[:,4].astype(int)[:,None]&np.array([1,2,4,8]))>0
    boundary=int(((abs(distances)>=1e-6)&mask).any(-1).sum())
    grouping=sum(group_components(rectangles[flags[:,3]==gid])-1 for gid in np.unique(flags[:,3]) if gid>0)
    return boundary,grouping


def close_boundary_mask(rectangles,flags,tolerance):
    low=rectangles[:,:2].min(0);high=(rectangles[:,:2]+rectangles[:,2:]).max(0)
    distances=np.column_stack((rectangles[:,0]-low[0],high[0]-rectangles[:,0]-rectangles[:,2],
                               high[1]-rectangles[:,1]-rectangles[:,3],rectangles[:,1]-low[1]))
    bits=np.array([1,2,4,8]);mask=(flags[:,4].astype(int)[:,None]&bits)>0
    return np.sum(np.where(mask&(abs(distances)<=tolerance),bits,0),axis=1)


def boundary_polish(rectangles,areas,flags,known,quality,rounds=4,deadline=float('inf')):
    current=rectangles.copy();score=quality(current);accepted=0
    for _ in range(rounds):
        if time.perf_counter()>=deadline:break
        low=current[:,:2].min(0);high=(current[:,:2]+current[:,2:]).max(0)
        groups={}
        for gid in np.unique(flags[:,3]):
            if gid>0:
                for component in connected_components(current,np.flatnonzero(flags[:,3]==gid)):
                    for i in component:groups[i]=component
        winner=None;best=score;seen=set()
        for i in np.flatnonzero(flags[:,4]>0):
            if time.perf_counter()>=deadline:break
            for bit,axis,upper in [(1,0,False),(2,0,True),(4,1,True),(8,1,False)]:
                if not int(flags[i,4])&bit:continue
                delta=(high[axis]-current[i,axis]-current[i,axis+2]) if upper else low[axis]-current[i,axis]
                if abs(delta)<1e-12:continue
                for members in ([int(i)],groups.get(int(i),[int(i)])):
                    key=(tuple(members),axis,float(delta))
                    if key in seen or (flags[members,1]>0).any():continue
                    seen.add(key)
                    candidate=current.copy();candidate[members,axis]+=delta
                    if not valid_layout(candidate,areas,flags,known):continue
                    value=quality(candidate)
                    if value<best-1e-8:best=value;winner=candidate
        if winner is None:break
        current,score=winner,best;accepted+=1
    return current,score,accepted

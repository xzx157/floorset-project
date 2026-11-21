"""Exact transitive reduction for positive-width separation DAG constraints."""

import heapq
import numpy as np
def reduce_pairs(n,first,second,choices):
    keep=np.zeros(len(first),dtype=bool)
    for axis in (0,1):
        indices=np.flatnonzero((choices>=2)==bool(axis))
        adjacent=[[] for _ in range(n)]
        degree=np.zeros(n,dtype=int)
        edge_index={}
        for k in indices:
            a,b=(int(first[k]),int(second[k])) if choices[k] in (0,2) else (int(second[k]),int(first[k]))
            adjacent[a].append(b);degree[b]+=1;edge_index[a,b]=int(k)
        queue=np.flatnonzero(degree==0).tolist();heapq.heapify(queue);order=[]
        while queue:
            i=heapq.heappop(queue);order.append(i)
            for j in adjacent[i]:
                degree[j]-=1
                if degree[j]==0:heapq.heappush(queue,j)
        if len(order)!=n:return None
        rank={node:i for i,node in enumerate(order)}
        reachable=[0]*n
        for i in reversed(order):
            bits=0
            for j in sorted(adjacent[i],key=rank.__getitem__):
                if not (bits>>j)&1:
                    keep[edge_index[i,j]]=True
                    bits |= (1<<j)|reachable[j]
            reachable[i]=bits
    return keep

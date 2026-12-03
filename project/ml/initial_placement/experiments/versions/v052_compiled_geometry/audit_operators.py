"""Differential checks against frozen kernels, including ties and tolerances."""
import json
import time
import numpy as np
from ..v020_refined_reference.topology import reduce_pairs as reference_reduce
from ..v020_refined_reference.kernels import group_components as reference_components
from ..v020_refined_reference.geometry import valid_layout as reference_valid
from . import kernels

def main():
    rng = np.random.default_rng(2026120302)
    kernels.warmup()
    graphs = []
    for n in (0, 1, 2, 21, 64, 65, 120, 129, 256):
        for trial in range(20):
            i, j = np.triu_indices(n, 1)
            use = rng.random(len(i)) < (.15 if trial%2 else .8)
            i, j = i[use], j[use]
            c = rng.integers(0, 4, len(i))
            if trial%3:
                ranks = [rng.permutation(n), rng.permutation(n)]
                for k in range(len(i)):
                    axis = int(c[k]>=2)
                    c[k] = 2*axis + int(ranks[axis][i[k]] > ranks[axis][j[k]])
            original = reference_reduce(n,i,j,c)
            compiled = kernels.reduce_pairs(n,i,j,c)
            assert (original is None and compiled is None) or np.array_equal(original,compiled)
            graphs.append((n,i,j,c))
    for n in (1,2,21,64,120):
        for trial in range(100):
            r = np.round(rng.uniform(0,10,(n,4)),1)
            r[:,2:] += .01
            if trial%2: r[:,:2] = np.arange(n)[:,None]*20
            flags = np.zeros((n,5));known = r.copy()
            flags[:,0] = rng.integers(0,2,n)
            flags[:,1] = rng.integers(0,2,n)
            areas = r[:,2]*r[:,3]
            if trial%4==0: r[-1,0] = -1e-12
            if trial%5==0: areas[0] /= 1.010000001
            assert reference_components(r) == kernels.group_components(r)
            assert reference_valid(r,areas,flags,known) == kernels.valid_layout(r,areas,flags,known)
    for dx in (0.,1e-6,np.nextafter(1e-6,0),np.nextafter(1e-6,np.inf),-.1):
        r = np.array([[0.,0.,1.,1.],[1.-dx,0.,1.,1.]])
        a=np.ones(2);f=np.zeros((2,5))
        assert reference_valid(r,a,f,r) == kernels.valid_layout(r,a,f,r)
    timing={}
    graph=[g for g in graphs if g[0]==120][-1]
    for name,fn in [('original',reference_reduce),('compiled',kernels.reduce_pairs)]:
        started=time.perf_counter()
        for _ in range(100): fn(*graph)
        timing[name]=time.perf_counter()-started
    print(json.dumps(dict(graph_checks=len(graphs),geometry_checks=505,graph_100_calls_seconds=timing)),flush=True)

if __name__=='__main__': main()

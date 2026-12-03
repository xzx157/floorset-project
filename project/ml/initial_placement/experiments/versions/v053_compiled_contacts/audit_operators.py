"""Differential contact graphs and exact floating accumulation checks."""
import json
import numpy as np
from ..v020_refined_reference.polish import contact_tree as original_contact
from ..v020_refined_reference.geometry import group_tree as original_group
from .kernels import contact_tree,group_tree,scatter_add,warmup

def main():
    warmup()
    rng=np.random.default_rng(2026120304)
    for trial in range(600):
        n=int(rng.integers(1,121))
        r=rng.uniform(0,10,(n,4));r[:,2:]+=.01
        if trial%2==0:r=np.round(r*10)/10
        f=np.zeros((n,5));f[:,3]=rng.integers(0,5,n)
        groups=[np.flatnonzero(f[:,3]==gid) for gid in np.unique(f[:,3]) if gid>0]
        class Q:pass
        q=Q();q.groups={3:groups}
        contacts=rng.normal(size=(n,n))
        a,b=original_contact(r,q);c,d=contact_tree(r,q)
        assert np.array_equal(a,c) and b==d,('contact',trial)
        assert np.array_equal(original_group(r,f,contacts),group_tree(r,f,contacts)),('group',trial)
        idx=rng.integers(0,n,500);j=rng.integers(0,n,500);v=rng.normal(size=500)
        before=rng.normal(size=(n,n));after=before.copy()
        np.add.at(before,(idx,j),v);scatter_add(after,(idx,j),v)
        assert np.array_equal(before,after)
        before=rng.normal(size=n);after=before.copy()
        np.add.at(before,idx,v);scatter_add(after,idx,v)
        assert np.array_equal(before,after)
    print(json.dumps(dict(contact_graphs=600,group_trees=600,bitwise_scatter_checks=1200)),flush=True)

if __name__=='__main__':main()

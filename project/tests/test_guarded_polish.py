"""Compiled baseline equivalence and reference-independent acceptance bounds."""

import importlib
import unittest
import numpy as np
import sys
from pathlib import Path

P='project.ml.initial_placement.experiments.versions.'
reference=importlib.import_module(P+'v005_neural_physics.kernels')
scan=importlib.import_module(P+'v008_guarded_polish.scanline')
post=importlib.import_module(P+'v008_guarded_polish.polish')
geometry=importlib.import_module(P+'v008_guarded_polish.geometry')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'iccad2026contest'))
from iccad2026_evaluate import compute_cost


class GuardedPolishTests(unittest.TestCase):
    def test_reference_independent_guard_bounds_official_quality(self):
        rng=np.random.default_rng(842)
        checked=0
        for _ in range(1000):
            nsoft=int(rng.integers(1,100));v=int(rng.integers(0,nsoft+1))
            before=(float(np.exp(rng.normal())),float(np.exp(rng.normal())),v)
            after=(before[0]*rng.uniform(.8,1.04),before[1]*rng.uniform(.8,1.04),max(0,v-int(rng.integers(0,4))))
            bound=post.quality_bound(before,after,nsoft)
            if bound>1:continue
            for _ in range(10):
                wr=before[0]*rng.uniform(.2,2.);ar=before[1]*rng.uniform(.2,2.)
                old=compute_cost(before[0]/wr-1,before[1]/ar-1,before[2]/nsoft,1.,True)
                new=compute_cost(after[0]/wr-1,after[1]/ar-1,after[2]/nsoft,1.,True)
                self.assertLessEqual(new,old+1e-12)
                checked+=1
        self.assertGreater(checked,1000)

    def test_guarded_qp_reduces_small_boundary_gap_and_preserves_hard_geometry(self):
        r=np.array([[0.,0.,1.,1.],[.02,1.,1.,1.]])
        flags=np.zeros((2,5));flags[0,1]=1;flags[:,4]=1
        empty=np.empty((0,3));areas=np.ones(2)
        result,d=post.polish(r,areas,flags,r,empty,empty,np.empty((0,2)),.3)
        self.assertTrue(geometry.valid_layout(np.array(result),areas,flags,r))
        np.testing.assert_array_equal(result[0],r[0])
        self.assertGreater(d['accepted'],0)
        self.assertLessEqual(d['quality_multiplier_bound'],1.)
        self.assertLess(d['final_primitives'][2],d['original_primitives'][2])

    def test_compiled_scanline_preserves_reference_decisions(self):
        rng=np.random.default_rng(842)
        for n in [1,3,8,21,60,120]:
            for _ in range(5):
                r=np.c_[rng.random((n,2)),rng.random((n,2))*.2+.05]
                flags=np.zeros((n,5));flags[:,3]=rng.integers(0,6,n)
                flags[:,4]=rng.choice([0,1,2,4,8,5,6,9,10],n)
                flags[0,1]=1
                np.testing.assert_array_equal(scan.greedy(r,flags),reference.greedy(r,flags))

    def test_tied_scanline_candidates_match_reference(self):
        for n in [4,12,30]:
            r=np.tile([0.,0.,1.,1.],(n,1));flags=np.zeros((n,5));flags[:,3]=1
            np.testing.assert_array_equal(scan.greedy(r,flags),reference.greedy(r,flags))


if __name__=='__main__':unittest.main()

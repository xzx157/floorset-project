"""Budget fallback and input-only proxy invariances."""

import importlib
import time
import unittest
import numpy as np

P='project.ml.initial_placement.experiments.versions.v007_budget_proxy'
proxy=importlib.import_module(P+'.proxy')
legal=importlib.import_module(P+'.legalize')
geometry=importlib.import_module(P+'.geometry')
conic=importlib.import_module(P+'.conic')


class BudgetProxyTests(unittest.TestCase):
    def test_proxy_is_translation_and_scale_equivariant(self):
        r=np.array([[0.,0.,1.,1.],[2.,3.,2.,1.],[4.,2.,1.,2.]])
        areas=r[:,2:].prod(-1);flags=np.zeros((3,5))
        b=np.array([[0.,1.,2.],[1.,2.,1.]]);p=np.array([[0.,0.,1.],[1.,2.,.5]])
        pins=np.array([[0.,4.],[5.,0.]])
        calibration=legal.CALIBRATION
        original=proxy.wire_reference(r,areas,flags,b,p,pins,calibration)
        shifted=r.copy();shifted[:,:2]+=[3.,7.]
        self.assertAlmostEqual(original,proxy.wire_reference(shifted,areas,flags,b,p,pins+[3.,7.],calibration),places=11)
        self.assertAlmostEqual(5*original,proxy.wire_reference(r*5,areas*25,flags,b,p,pins*5,calibration),places=10)

    def test_expired_budget_keeps_a_nonnegative_hard_feasible_result(self):
        r=np.array([[0.,0.,1.,1.],[.5,.3,1.,1.],[1.,.7,1.,1.]])
        flags=np.zeros((3,5));flags[0,1]=1;flags[:,3]=1
        areas=np.ones(3);empty=np.empty((0,3))
        positions,diagnostic=legal.legalize(r,areas,flags,r,np.zeros((3,3,4)),np.zeros((3,3)),empty,empty,np.empty((0,2)),time.perf_counter()-1.)
        self.assertTrue(geometry.valid_layout(np.array(positions),areas,flags,r))
        self.assertTrue(diagnostic['budget_exhausted'])
        np.testing.assert_array_equal(positions[0],r[0])

    def test_expired_conic_does_not_start_another_solve(self):
        r=np.array([[0.,0.,1.,1.]])
        self.assertEqual(conic.repair(r,np.ones(1),np.zeros((1,5)),r,np.array([-1]),[],np.empty((0,2)),np.zeros((1,1,4)),None,deadline=time.perf_counter()-1.),[])

    def test_proxy_fit_uses_distinct_training_and_validation_selections(self):
        model=legal.CALIBRATION['reference_proxy'];records=model['evaluation']
        self.assertEqual(records['training']['layouts'],3000)
        self.assertEqual(records['validation']['layouts'],1024)
        self.assertNotEqual(records['training']['source_selection_sha256'],records['validation']['source_selection_sha256'])
        self.assertEqual(model['features'],proxy.FEATURES)


if __name__=='__main__':unittest.main()

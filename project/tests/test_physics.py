"""Geometry-gradient, conic-area, topology and nonnegative-output checks."""

from importlib import import_module
import unittest
import numpy as np

P='project.ml.initial_placement.experiments.versions.v005_neural_physics'
continuous=import_module(P+'.continuous')
geometry=import_module(P+'.geometry')
conic=import_module(P+'.conic')
kernels=import_module(P+'.kernels')
topology=import_module(P+'.topology')


class PhysicsTests(unittest.TestCase):
    def test_analytic_gradient_matches_finite_differences(self):
        base=np.array([[.05,.07,.2,.3],[.19,.1,.25,.22],[.5,.4,.12,.14]])
        centers=base[:,:2]+base[:,2:]/2
        z=np.r_[centers.T.reshape(-1),[.07,-.03,.1],.8,.9]
        flags=np.zeros((3,5));flags[0,4]=1;flags[1,4]=4
        args=(base,np.arange(3,dtype=np.int64),np.array([[0.,1.,1.],[1.,2.,.7]]),
              np.array([[0.,2.,.8]]),np.array([[.8,.9]]),flags,np.array([[0.,1.]]),.2,1.03,30.)
        value,gradient=continuous.energy(z,*args)
        estimated=np.empty(len(z))
        for i in range(len(z)):
            left=z.copy();right=z.copy();left[i]-=1e-6;right[i]+=1e-6
            estimated[i]=(continuous.energy(right,*args)[0]-continuous.energy(left,*args)[0])/2e-6
        self.assertTrue(np.isfinite(value))
        np.testing.assert_allclose(gradient,estimated,rtol=2e-5,atol=2e-5)

    def test_reduction_preserves_positive_extent_separation(self):
        i,j=np.triu_indices(5,1)
        keep=topology.reduce_pairs(5,i,j,np.zeros(len(i),dtype=int))
        self.assertEqual(int(keep.sum()),4)
        widths=np.array([.2,.3,.1,.4,.2])
        positions=np.r_[0.,np.cumsum(widths[:-1])]
        self.assertTrue(np.all(positions[j]-positions[i]>=widths[i]-1e-14))
        self.assertIsNone(topology.reduce_pairs(3,np.array([0,0,1]),np.array([1,2,2]),np.array([0,1,0])))

    def test_soc_area_and_shared_shapes_keep_all_hard_conditions(self):
        r=np.array([[0.,0.,1.,1.],[4.,0.,1.,1.],[8.,0.,1.,1.]])
        areas=np.ones(3);flags=np.zeros((3,5));flags[0,1]=1;flags[1:,2]=1;flags[:,3]=1
        base,index,groups=geometry.shared_shapes(r,areas,flags,r)
        for edges in [np.array([[0.,1.,1.],[1.,2.,1.]]),np.empty((0,3))]:
            quality=kernels.LayoutQuality(areas,flags,edges,np.empty((0,3)),np.empty((0,2)),8.)
            outputs=conic.repair(base,areas,flags,r,index,groups,np.array([[0.,1.],[1.,2.]]),
                                 np.zeros((3,3,4)),quality,True,True)
            self.assertTrue(outputs)
            emitted=geometry.emit(outputs[-1],flags,r,index<0,base)
            self.assertTrue(geometry.valid_layout(emitted,areas,flags,r))
            np.testing.assert_array_equal(emitted[0],r[0])
            np.testing.assert_array_equal(emitted[1,2:],emitted[2,2:])

    def test_negative_preplacement_is_rejected_and_recovery_is_nonnegative(self):
        r=np.array([[-.2,-.3,1.,1.],[.1,.2,1.,1.]])
        flags=np.zeros((2,5));flags[0,1]=1
        with self.assertRaisesRegex(ValueError,'Negative preplaced'):
            geometry.shared_shapes(r,np.ones(2),flags,r)
        flags[:]=0
        result=kernels.greedy(r,flags)
        self.assertTrue((result[:,:2]>=0).all())
        self.assertTrue(geometry.valid_layout(result,np.ones(2),flags,r))

    def test_feasible_witness_recovers_an_impossible_anchor_order(self):
        r=np.array([[0.,0.,1.,1.],[2.,0.,1.,1.],[1.,0.,2.,1.]])
        flags=np.zeros((3,5));flags[:,0]=1;flags[:2,1]=1
        areas=r[:,2:].prod(-1)
        base,index,groups=geometry.shared_shapes(r,areas,flags,r)
        quality=kernels.LayoutQuality(areas,flags,np.empty((0,3)),np.empty((0,3)),np.empty((0,2)),8.)
        outputs=conic.repair(base,areas,flags,r,index,groups,np.empty((0,2)),
                             np.zeros((3,3,4)),quality,False,False)
        self.assertTrue(outputs)
        emitted=geometry.emit(outputs[-1],flags,r,index<0,base)
        self.assertTrue(geometry.valid_layout(emitted,areas,flags,r))
        np.testing.assert_array_equal(emitted[:2],r[:2])


if __name__=='__main__':unittest.main()

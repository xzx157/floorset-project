"""Shifted outlines, exact polygon contact and checked boundary repairs."""

import unittest
from importlib import import_module
import numpy as np
import torch
from scipy import sparse
from shapely.geometry import box
from shapely.ops import unary_union
from project.ml.initial_placement.transformer_dataset import allowed_geometry

P='project.ml.initial_placement.experiments.versions.v006_constraint_polish'
c=import_module(P+'.continuous');g=import_module(P+'.geometry')
cone=import_module(P+'.conic');kernels=import_module(P+'.kernels')
polish=import_module(P+'.polish');contacts=import_module(P+'.contact_repair')


class ConstraintPolishTests(unittest.TestCase):
    def test_l1_boundary_slacks_do_not_turn_conflicts_into_hard_failure(self):
        r=np.array([[3.,4.,1.,1.],[0.,4.,1.,1.]])
        flags=np.zeros((2,5));flags[:,1]=1;flags[:,4]=[1,2]
        areas=np.ones(2);base,index,groups=g.shared_shapes(r,areas,flags,r)
        quality=kernels.LayoutQuality(areas,flags,np.empty((0,3)),np.empty((0,3)),np.empty((0,2)),1.)
        outputs=cone.repair(base,areas,flags,r,index,groups,np.empty((0,2)),np.zeros((2,2,4)),quality,False,False)
        self.assertTrue(outputs)
        np.testing.assert_array_equal(outputs[-1],r)

    def test_l1_contact_penalty_closes_feasible_gaps(self):
        r=np.array([[0.,0.,1.,1.],[3.,0.,1.,1.],[6.,0.,1.,1.]])
        flags=np.zeros((3,5));flags[:,0]=1;flags[0,1]=1;flags[:,3]=1;flags[:,4]=[9,8,10]
        areas=np.ones(3);base,index,groups=g.shared_shapes(r,areas,flags,r)
        quality=kernels.LayoutQuality(areas,flags,np.empty((0,3)),np.empty((0,3)),np.empty((0,2)),1.)
        outputs=cone.repair(base,areas,flags,r,index,groups,np.array([[0.,1.],[1.,2.]]),np.zeros((3,3,4)),quality,False,True)
        self.assertTrue(outputs)
        result=g.emit(outputs[-1],flags,r,index<0,base)
        self.assertTrue(g.valid_layout(result,areas,flags,r))
        self.assertEqual(kernels.group_components(result),1)

    def test_compiled_wire_quadratic_matches_sparse_algebra(self):
        rng=np.random.default_rng(23)
        jac=sparse.random(100,30,density=.1,format='csr',random_state=rng)
        weights=rng.random(100);offsets=rng.normal(size=100)
        matrix=np.zeros((30,30));linear=np.zeros(30)
        cone.accumulate_wire(matrix,linear,jac.indptr,jac.indices,jac.data,weights,offsets)
        np.testing.assert_allclose(matrix,(jac.T@sparse.diags(weights)@jac).toarray(),rtol=1e-13,atol=1e-13)
        np.testing.assert_allclose(linear,jac.T@(weights*offsets),rtol=1e-13,atol=1e-13)

    def test_original_known_coordinates_are_bitwise_preserved_and_masked(self):
        target=torch.tensor([[104.,62.,16.,16.],[104.,78.,15.,14.],[.13,.27,.39,.41]])
        flags=torch.zeros((3,5));flags[:2,1]=1;flags[2,0]=1
        known=allowed_geometry(target,flags)
        self.assertTrue(torch.equal(known[:2],target[:2]))
        self.assertEqual(float(known[0,1]+known[0,3]),float(known[1,1]))
        self.assertTrue(torch.equal(known[2,:2],torch.tensor([-1.,-1.])))
        self.assertTrue(torch.equal(known[2,2:],target[2,2:]))

    def test_shifted_outline_analytic_gradient(self):
        base=np.array([[.05,.07,.2,.3],[.19,.1,.25,.22],[.5,.4,.12,.14]])
        centers=base[:,:2]+base[:,2:]/2
        z=np.r_[centers.T.reshape(-1),[.07,-.03,.1],.02,.03,.8,.9]
        flags=np.zeros((3,5));flags[0,4]=9;flags[1,4]=6
        args=(base,np.arange(3,dtype=np.int64),np.array([[0.,1.,1.],[1.,2.,.7]]),
              np.array([[0.,2.,.8]]),np.array([[.8,.9]]),flags,np.array([[0.,1.]]),.2,1.03,30.)
        value,gradient=c.energy(z,*args);estimated=np.zeros(len(z))
        for i in range(len(z)):
            left=z.copy();right=z.copy();left[i]-=1e-6;right[i]+=1e-6
            estimated[i]=(c.energy(right,*args)[0]-c.energy(left,*args)[0])/2e-6
        np.testing.assert_allclose(gradient,estimated,rtol=2e-5,atol=2e-5)

    def test_boundary_coordinates_are_relative_to_actual_bbox(self):
        r=np.array([[3.,4.,1.,1.],[5.,4.,1.,1.]])
        flags=np.zeros((2,5));flags[0,1]=1;flags[:,3]=1;flags[:,4]=[9,10]
        areas=np.ones(2);base,index,groups=g.shared_shapes(r,areas,flags,r)
        projection=g.solver_flags(flags,r);np.testing.assert_array_equal(projection,flags)
        quality=kernels.LayoutQuality(areas,flags,np.empty((0,3)),np.empty((0,3)),np.empty((0,2)),1.)
        outputs=cone.repair(base,areas,projection,r,index,groups,np.array([[0.,1.]]),np.zeros((2,2,4)),quality)
        self.assertTrue(outputs)
        result=g.emit(outputs[-1],flags,r,index<0,base)
        self.assertTrue(g.valid_layout(result,areas,flags,r))
        self.assertAlmostEqual(result[:,0].min(),3.,places=6)
        self.assertAlmostEqual(result[:,1].min(),4.,places=6)
        self.assertLess(abs(result[1,1]-4.),1e-6)

    def test_only_impossible_anchor_boundary_bits_are_relaxed(self):
        r=np.array([[3.,4.,1.,1.],[4.,5.,1.,1.]])
        flags=np.zeros((2,5));flags[:,1]=1;flags[:,4]=[9,3]
        result=g.solver_flags(flags,r)
        self.assertEqual(result[0,4],9)
        self.assertEqual(result[1,4],2)

    def test_component_translation_keeps_contact_and_frozen_geometry(self):
        r=np.array([[1.,0.,1.,1.],[2.,0.,1.,1.],[6.,0.,1.,1.]])
        flags=np.zeros((3,5));flags[:2,3]=1;flags[0,4]=1;flags[2,1]=1
        areas=np.ones(3)
        quality=kernels.LayoutQuality(areas,flags,np.empty((0,3)),np.empty((0,3)),np.empty((0,2)))
        # The independent anchor keeps the true left edge at zero.
        r[2]=[0.,3.,1.,1.]
        result,score,count=polish.boundary_polish(r,areas,flags,r,quality)
        self.assertGreater(count,0);self.assertLess(score,quality(r))
        self.assertEqual(kernels.group_components(result[:2]),1)
        np.testing.assert_array_equal(result[2],r[2])
        self.assertTrue(g.valid_layout(result,areas,flags,r))

    def test_tiny_polygon_gaps_are_not_counted_as_connected(self):
        for gap in [0.,1e-12,-1e-12]:
            r=np.array([[0.,0.,1.,1.],[1.+gap,0.,1.,1.]])
            union=unary_union([box(*a[:2],*(a[:2]+a[2:])) for a in r])
            expected=len(union.geoms) if union.geom_type=='MultiPolygon' else 1
            self.assertEqual(len(contacts.connected_components(r,[0,1])),expected)


if __name__=='__main__':unittest.main()

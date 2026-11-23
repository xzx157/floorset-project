"""Prefix supervision and actual-work accounting contracts."""
import time
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.cases import synthetic_case
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import SearchConfig
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import AnnealingConfig
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.environment import CalibratedEnvironment
from project.ml.layout_refinement.experiments.versions.v016_work_control import greedy,sizing
from project.ml.layout_refinement.experiments.versions.v016_work_control.engine import size_pass,budget_scores,BUDGET_FEATURES,solve
from project.ml.layout_refinement.experiments.versions.v016_work_control.model import load_model,TARGET
from project.ml.layout_refinement.experiments.versions.v014_bounded_quality.models import Forest

class Reference:
    def predict(self,x):return np.tile([np.log(.3),0.],(len(np.atleast_2d(x)),1))

class WorkTests(unittest.TestCase):
    def setUp(self):
        p,i=synthetic_case(8,42)
        self.env=CalibratedEnvironment(p,i.layout,2.,Reference())
    def test_observer_records_real_prefix_and_best_is_monotone(self):
        def optimize(problem,rooms,raw,*args,objective,**kwargs):
            return SimpleNamespace(status='ok',layout=raw.copy(),cost=objective.measure(raw)[0],diagnostics={'lp_calls':1})
        cfg=SearchConfig(size_trials=5)
        anneal=AnnealingConfig(proposals=24,lp_trials=16)
        with patch.object(greedy,'optimize_geometry',side_effect=optimize),patch.object(sizing,'optimize_geometry',side_effect=optimize):
            full,record=size_pass(self.env,self.env.legacy.initial,cfg,anneal,16,time.perf_counter()+30,2.,0)
            self.assertEqual(record['actual_lp'],16)
            costs=[r['cost'] for r in record['trace']]
            self.assertTrue(all(b<=a+1e-12 for a,b in zip(costs,costs[1:])))
            for cap in (1,2,4,8):
                _,short=size_pass(self.env,self.env.legacy.initial,cfg,anneal,cap,time.perf_counter()+30,2.,0)
                self.assertEqual(short['actual_lp'],cap)
                self.assertAlmostEqual(short['cost'],record['trace'][cap-1]['cost'])
    def test_zero_time_records_censoring_not_fake_completed_work(self):
        _,record=size_pass(self.env,self.env.legacy.initial,SearchConfig(),AnnealingConfig(),4,time.perf_counter()-1,1.,0)
        self.assertEqual(record['actual_lp'],0)
        self.assertTrue(record['censored'])
    def test_prediction_receives_planned_lp_not_future_elapsed_time(self):
        self.env.set_baseline(self.env.root.raw)
        class Model:
            metadata={}
            def tree_predictions(model,x):
                self.assertEqual(x.shape[1],len(BUDGET_FEATURES))
                self.assertEqual(x[0,-1],.5)
                return np.zeros((1,len(x),3))
        scores=budget_scores(self.env,[self.env.root],Model(),4)
        self.assertEqual(len(scores),1)
    def test_zero_budget_returns_legal_initial_without_search(self):
        p,i=synthetic_case(8,42)
        with patch('project.ml.layout_refinement.experiments.versions.v016_work_control.engine.CalibratedEnvironment') as env:
            layout,record=solve(p,i,None,Reference(),SearchConfig(),AnnealingConfig(),fixed=False,seconds=0.)
        env.assert_not_called()
        np.testing.assert_array_equal(layout,i.layout)
        self.assertEqual(record['lp_calls'],0)
        self.assertFalse(record['fixed_work_complete'])
    def test_real_lp_prefix_matches_direct_cap(self):
        cfg=SearchConfig(size_trials=5)
        anneal=AnnealingConfig(proposals=24,lp_trials=16)
        _,full=size_pass(self.env,self.env.legacy.initial,cfg,anneal,16,time.perf_counter()+30,2.,0)
        self.assertEqual(full['actual_lp'],16)
        for cap in (2,4,8):
            _,short=size_pass(self.env,self.env.legacy.initial,cfg,anneal,cap,time.perf_counter()+30,2.,0)
            self.assertEqual(short['actual_lp'],cap)
            np.testing.assert_allclose(short['metrics'],full['trace'][cap-1]['metrics'],rtol=1e-10,atol=1e-10)
    def test_budget_weight_loader_rejects_old_target_and_schema(self):
        metadata=dict(role='post_sizing',training_split='training',target=TARGET,budget_grid=[1,2,4,8,16],blend=1.,risk=0.)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'ml/layout_refinement/benchmarks') as folder:
            model=Forest.fit(np.zeros((8,len(BUDGET_FEATURES))),np.zeros((8,3)),BUDGET_FEATURES,
                trees=1,max_depth=0,min_leaf=2,metadata=metadata)
            path=Path(folder)/'valid.npz';model.save(path)
            self.assertEqual(load_model(path).metadata['target'],TARGET)
            model.metadata['target']='post_sizing_component_residual/v1'
            path=Path(folder)/'old.npz';model.save(path)
            with self.assertRaises(ValueError):load_model(path)

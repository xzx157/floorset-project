"""No outcome leakage, exact best-so-far rewards and real PPO parameter updates."""
import copy
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
from project.ml.layout_refinement.experiments.versions.v017_selection_ppo.features import STATIC_FEATURES,ACTOR_FEATURES,STATE_FEATURES,candidate_features
from project.ml.layout_refinement.experiments.versions.v017_selection_ppo.policy import Policy,PPOTrainer
from project.ml.layout_refinement.experiments.versions.v017_selection_ppo.simulator import rollout


class SelectionTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(11)
        self.table=dict(group='toy',blocks=21,features=rng.normal(size=(10,len(STATIC_FEATURES))).tolist(),
            raw_costs=np.linspace(2.,3.,10).tolist(),baseline_cost=3.,
            costs={'8':[2.7,2.6,2.5,2.4,2.3,2.2,2.1,2.,1.9,1.8],'16':[2.6,2.5,2.4,2.3,2.2,2.1,2.,1.9,1.8,1.7]})
        self.policy=Policy(seed=7)
    def test_reward_telescopes_to_actual_best_and_never_reselects(self):
        path,bootstrap,r=rollout(self.table,self.policy,np.random.default_rng(0),lp=16,slots=5)
        self.assertEqual(len(r['chosen']),len(set(r['chosen'])))
        self.assertEqual(r['chosen'][0],0)
        self.assertEqual(bootstrap,0.)
        self.assertAlmostEqual(sum(t.reward for t in path),100*np.log(2.6/r['cost']))
        self.assertTrue(all(t.reward>=0 for t in path))
    def test_unobserved_outcomes_do_not_enter_action_or_critic_inputs(self):
        other=copy.deepcopy(self.table);other['costs']['16'][1:]=[9.]*9
        a,_,_=rollout(self.table,self.policy,np.random.default_rng(9),lp=16,slots=1)
        b,_,_=rollout(other,self.policy,np.random.default_rng(9),lp=16,slots=1)
        np.testing.assert_array_equal(a[0].moves,b[0].moves)
        np.testing.assert_array_equal(a[0].state,b[0].state)
        self.assertEqual(a[0].action,b[0].action)
        self.assertNotEqual(a[0].reward,b[0].reward)
    def test_dimensions_budget_and_nonfinite_guards(self):
        path,_,_=rollout(self.table,self.policy,np.random.default_rng(0),lp=8,slots=2)
        self.assertEqual(path[0].moves.shape[1],len(ACTOR_FEATURES))
        self.assertEqual(len(path[0].state),len(STATE_FEATURES))
        with self.assertRaises(ValueError):rollout(self.table,self.policy,np.random.default_rng(0),lp=4)
        x=np.asarray(self.table['features']);x[0,0]=np.nan
        with self.assertRaises(ValueError):self.policy.inputs(x,self.table['raw_costs'],2.,3.,2,16,10)
    def test_actual_ppo_update_changes_actor_and_critic(self):
        paths=[rollout(self.table,self.policy,np.random.default_rng(s),slots=5)[:2] for s in range(8)]
        before=copy.deepcopy(self.policy.parameters)
        result=PPOTrainer(self.policy,rate=.001).update(paths,gae_lambda=1.)
        self.assertEqual(result['transitions'],40)
        self.assertGreater(np.linalg.norm(self.policy.parameters['actor_w']-before['actor_w']),0)
        self.assertGreater(np.linalg.norm(self.policy.parameters['critic_w']-before['critic_w']),0)
    def test_new_schema_roundtrip_and_immutable_checkpoint(self):
        self.policy.metadata=dict(training_split='training',reward='best_log_improvement/v1')
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'ml/layout_refinement/benchmarks') as folder:
            path=Path(folder)/'policy.npz';self.policy.save(path);restored=Policy.load(path)
            for k,v in self.policy.parameters.items():np.testing.assert_array_equal(v,restored.parameters[k])
            with self.assertRaises(FileExistsError):self.policy.save(path)
            self.policy.metadata['reward']='old_difference';wrong=Path(folder)/'wrong.npz';self.policy.save(wrong)
            with self.assertRaises(ValueError):Policy.load(wrong)
    def test_relation_gaps_distinguish_equal_violation_counts(self):
        flags=np.zeros((3,5),dtype=int);flags[:2,3]=1;flags[0,4]=2
        graph=SimpleNamespace(count=3,order=[(0,[(1,0)]),(1,[(2,1)])])
        raw=np.array([[0.,0.,1.,1.],[2.,0.,1.,1.],[8.,0.,1.,1.]])
        other=raw.copy();other[1,0]=3.
        env=SimpleNamespace(problem=SimpleNamespace(block_count=3,constraints=flags),objective=SimpleNamespace(scale=1.),
            sizes=np.ones((3,2)),reference_xy=raw[:,:2],observations=lambda nodes:np.zeros((len(nodes),61)))
        env.state=lambda node:SimpleNamespace(decoder=SimpleNamespace(axes=[graph,graph],decode=lambda *args:(node.raw.copy(),node.raw.copy())))
        x=candidate_features(env,[SimpleNamespace(raw=raw),SimpleNamespace(raw=other)])
        self.assertEqual(x[0,STATIC_FEATURES.index('group_contact_fraction')],0.)
        self.assertEqual(x[1,STATIC_FEATURES.index('group_contact_fraction')],0.)
        self.assertEqual(x[0,STATIC_FEATURES.index('group_gap_mean')],1.)
        self.assertEqual(x[1,STATIC_FEATURES.index('group_gap_mean')],2.)
        self.assertEqual(x[0,STATIC_FEATURES.index('boundary_gap_mean')],8.)
    def test_raw_graph_reproducible_and_old_actor_is_not_called(self):
        import time
        from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.cases import synthetic_case
        from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import SearchConfig
        from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import AnnealingConfig
        from project.ml.layout_refinement.experiments.versions.v017_selection_ppo.search import prepare,candidate_seed
        problem,initial=synthetic_case(8,42)
        reference=SimpleNamespace(predict=lambda x:np.tile([np.log(.3),0.],(len(np.atleast_2d(x)),1)))
        def size(env,state,*args):return state.raw.copy(),{'actual_lp':16}
        with patch('project.ml.layout_refinement.experiments.versions.v017_selection_ppo.search.size_pass',side_effect=size):
            first=prepare(problem,initial.layout,reference,SearchConfig(),AnnealingConfig(),17,time.perf_counter()+30,fast_limit=80)
            second=prepare(problem,initial.layout,reference,SearchConfig(),AnnealingConfig(),17,time.perf_counter()+30,fast_limit=80)
        self.assertEqual(first[3]['cache_sha256'],second[3]['cache_sha256'])
        self.assertEqual([candidate_seed(n,17) for n in first[4]],[candidate_seed(n,17) for n in second[4]])
        self.assertEqual(len(first[4]),24)
    def test_uniform_baseline_expectation_matches_exhaustive_slates(self):
        from itertools import permutations
        from project.scripts.evaluate_selection_ppo import random_expectation
        t=dict(baseline_cost=5.,baseline_official_cost=5.,costs={'16':[4.,3.,3.,2.]},official_costs={'16':[4.,3.,3.,2.]})
        actual=[min(4.,*(t['costs']['16'][i] for i in slate)) for slate in permutations(range(1,4),2)]
        expected,official=random_expectation(t,16,2)
        self.assertAlmostEqual(expected,float(np.mean(actual)))
        self.assertAlmostEqual(official,float(np.mean(actual)))


if __name__=='__main__':unittest.main()

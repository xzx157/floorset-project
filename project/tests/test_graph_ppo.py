"""PPO must guide the original topology graph and log its true ranking density."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import hashlib
import numpy as np
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import Policy,PPOTrainer
from project.ml.layout_refinement.experiments.versions.v018_graph_ppo.rollout import menu_ranking,graph_rollout,collect
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.cases import synthetic_case
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import SearchConfig,InitialPlacement
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import AnnealingConfig
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.environment import CalibratedEnvironment
from project.ml.layout_refinement.experiments.versions.v015_deferred_quality.search import GuidedTopologyRefiner,GuidedSearchBudget


class Reference:
    def predict(self,x):return np.tile([np.log(.3),0.],(len(np.atleast_2d(x)),1))


class GraphTests(unittest.TestCase):
    def make(self):
        p,i=synthetic_case(8,42);policy=Policy(2)
        guide=GuidedTopologyRefiner(policy,Reference(),SimpleNamespace(),geometry_config=SearchConfig(),annealing=AnnealingConfig())
        env=CalibratedEnvironment(p,i.layout,2.,guide.reference_model);env.set_baseline(i.layout)
        return p,i,guide,env
    def test_pl_log_probabilities_match_the_actual_masked_policy(self):
        policy=Policy(7);rng=np.random.default_rng(21);moves=rng.normal(size=(64,36));state=rng.normal(size=13)
        priors,path=menu_ranking(policy,state,moves,rng)
        self.assertEqual(len(path),63);self.assertEqual(len(set(priors)),64)
        for transition in path:
            _,logp,_=policy.distribution(transition.moves)
            self.assertAlmostEqual(transition.logp,float(logp[transition.action]),places=11)
    def test_greedy_ranking_is_exactly_the_original_deployed_rule(self):
        p,i,guide,env=self.make();nodes,actions=env.candidates(env.root,64,32,16384,128,np.random.default_rng(0),lambda:False)
        moves=env.move_features(env.root,nodes,actions,8);_,scores,_=guide.policy.distribution(moves)
        priors,path=menu_ranking(guide.policy,moves[0,:13],moves,np.random.default_rng(0),False)
        expected=np.empty(len(nodes))
        for rank,index in enumerate(np.argsort(-scores,kind='stable')):expected[index]=1-rank/max(1,len(nodes)-1)
        np.testing.assert_array_equal(priors,expected);self.assertEqual(path,[])
    def test_greedy_graph_matches_the_unchanged_v032_refine_implementation(self):
        p,i,guide,env=self.make();captured={}
        def signature(e):
            rows=sorted((repr(n.topology),hashlib.sha256(n.raw.tobytes()).hexdigest()) for n in e.cache.values())
            return hashlib.sha256(repr(rows).encode()).hexdigest()
        def shortlist(e,limit):captured['cache']=signature(e);return []
        guide._shortlist=shortlist
        def sizing(e,state,*args):
            return SimpleNamespace(layout=state.raw.copy(),cost=e.objective.measure(state.raw)[0],calls=16,lp_calls=16,trials=517,failure_reasons={})
        with patch('project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search.evaluate_sizes',side_effect=sizing):
            guide.refine(p,i,GuidedSearchBudget(max_seconds=100.,max_fast_scores=128,max_sizing_evaluations=2))
        _,record=graph_rollout(env,guide,128,np.random.default_rng(0),stochastic=False)
        self.assertEqual(captured['cache'],record['cache_sha256'])
    def test_actor_changes_which_topologies_are_searched(self):
        signatures=[]
        from project.ml.layout_refinement.experiments.versions.v010_soft_observation.environment import MOVE_FEATURES
        for feature in ('turn','grow'):
            p,i,guide,env=self.make();column=MOVE_FEATURES.index(feature)
            class Biased:
                def distribution(self,x):
                    scores=20*x[:,column];scores-=scores.max();logp=scores-np.log(np.exp(scores).sum())
                    return None,logp,np.exp(logp)
                def value(self,x):return 0.
            guide.policy=Biased()
            _,r=graph_rollout(env,guide,512,np.random.default_rng(0),stochastic=False);signatures.append(r['cache_sha256'])
        self.assertNotEqual(*signatures)
    def test_terminal_reward_matches_real_layout_and_failed_sizing_is_not_accepted(self):
        p,i,guide,env=self.make();guide._shortlist=lambda e,n:list(e.cache.values())[1:7]
        case=dict(group='fixture',problem=p,initial=i.layout,baseline=i.layout,cache={})
        def failure(*args):return dict(cost=None,lp_calls=0,trials=517,complete=True),False
        with patch('project.ml.layout_refinement.experiments.versions.v018_graph_ppo.rollout.geometry_outcome',side_effect=failure):
            path,bootstrap,r=collect(case,guide,np.random.default_rng(0),128)
        self.assertTrue(len(path)>0);self.assertEqual(bootstrap,0.)
        self.assertEqual(r['best_cost'],r['baseline_cost']);self.assertEqual(sum(t.reward for t in path),0.)
    def test_rank_reward_updates_the_same_actor_and_critic_shapes(self):
        rng=np.random.default_rng(42);policy=Policy(8);paths=[]
        before=policy.parameters['actor_w'].copy()
        for reward in (1.,4.):
            _,path=menu_ranking(policy,rng.normal(size=13),rng.normal(size=(16,36)),rng)
            path[-1].reward=reward;paths.append((path,0.))
        PPOTrainer(policy,rate=.001).update(paths,epochs=2,gae_lambda=1.)
        self.assertEqual(policy.parameters['actor_w'].shape,(36,24));self.assertEqual(policy.parameters['critic_w'].shape,(13,24))
        self.assertGreater(np.linalg.norm(policy.parameters['actor_w']-before),0.)


if __name__=='__main__':unittest.main()

"""The greedy control variate must not change the expected policy gradient."""
from itertools import permutations
import unittest
import numpy as np
from project.ml.layout_refinement.experiments.versions.v019_graph_advantage.train import centered_return


class AdvantageTests(unittest.TestCase):
    def test_centering_is_exactly_relative_final_cost(self):
        value,raw,baseline=centered_return(5.,3.,2.5)
        self.assertAlmostEqual(value,100*np.log(3./2.5))
        self.assertAlmostEqual(value,raw-baseline)
        self.assertLess(centered_return(5.,3.,4.)[0],0)
        self.assertEqual(centered_return(5.,3.,3.)[0],0.)
    def test_action_independent_baseline_preserves_exact_pl_expected_gradient(self):
        logits=np.array([.3,-.4,.7]);original=np.zeros(3);centered=np.zeros(3);probability=0.
        for order in permutations(range(3)):
            remaining=list(range(3));p=1.;score=np.zeros(3)
            for chosen in order[:-1]:
                s=logits[remaining];prob=np.exp(s-s.max());prob/=prob.sum();local=remaining.index(chosen)
                p*=prob[local];score[remaining]-=prob;score[chosen]+=1.;remaining.remove(chosen)
            reward=2*order[0]-order[1]+.3;original+=p*reward*score;centered+=p*(reward-1.7)*score;probability+=p
        self.assertAlmostEqual(probability,1.)
        np.testing.assert_allclose(original,centered,atol=1e-12)


if __name__=='__main__':unittest.main()

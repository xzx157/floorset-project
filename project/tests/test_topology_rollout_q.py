import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from project.ml.layout_refinement.experiments.versions.v055_topology_a_q.search import ACTIONS, FEATURES
from project.ml.layout_refinement.experiments.versions.v056_topology_rollout_q import policy, train


class TopologyRolloutQTest(unittest.TestCase):
    def test_tree_backs_up_only_terminal_evaluations(self):
        features = np.zeros((len(ACTIONS), len(FEATURES)))

        def observe(path):
            mask = [len(path) < 2, False, path in ((), (policy.BREADTH,))]
            return SimpleNamespace(mask=np.asarray(mask), features=features)

        search = SimpleNamespace(observe=observe, expand=lambda state, menu, action: (*state, action))
        labels = {(policy.RAW, policy.RAW): 1.1, (policy.BREADTH, policy.RAW): 1.2,
                  (policy.BREADTH, policy.BREADTH): 1.03}
        tree = train.rollout_tree(search, (), labels.__getitem__)
        examples = []
        self.assertEqual(train.back_up(tree, examples), 1.03)
        self.assertEqual(len(examples), 2)
        self.assertAlmostEqual(examples[-1][1], 100. * math.log(1.1 / 1.03))

    def test_remaining_steps_can_flip_the_preferred_action(self):
        menu = np.zeros((len(ACTIONS), len(FEATURES)))
        menu[policy.BREADTH, policy.LOCAL] = .01
        menu[:, 1] = .25
        late_menu = menu.copy()
        menu[:, 1] = .5
        pairs = np.stack([policy.pair_features(menu), policy.pair_features(late_menu)] * 8)
        model, _ = policy.fit(pairs, np.asarray([.2, -.2] * 8))
        self.assertEqual(model.choose(menu, [True, False, True]), policy.BREADTH)
        self.assertEqual(model.choose(late_menu, [True, False, True]), policy.RAW)
        self.assertEqual(model.choose(menu, [True, False, False]), policy.RAW)
        project = Path(__file__).resolve().parents[1]
        with TemporaryDirectory(prefix=".tmp-topology-rollout-q-", dir=project) as folder:
            path = Path(folder) / "q.npz"
            replace(model, margin=None).save(path)
            frozen = policy.RolloutPolicy.load(path)
        self.assertEqual(frozen.choose(menu, [True, False, True]), policy.RAW)

    def test_calibration_can_reject_a_harmful_switch(self):
        width = len(policy.PAIR_FEATURES)
        model = policy.RolloutPolicy(np.zeros(width), np.ones(width), np.r_[.1, np.zeros(width)])
        tree = train.Branch(tuple(np.zeros(width)), 1.05, 1.2)
        selected, _ = train.calibrate(model, [{"blocks": 50, "tree": tree}])
        self.assertIsNone(selected.margin)
        self.assertEqual(train.predict_rollout(tree, selected), (1.05, 0))


if __name__ == "__main__":
    unittest.main()

"""Soft-constraint observation semantics, migration, training and inference."""

from contextlib import redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput, check_layout
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.cases import synthetic_case
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.environment import (
    MOVE_FEATURES as OLD_MOVES, STATE_FEATURES as OLD_STATE,
    TopologyEnvironment as OldEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ppo import Policy as OldPolicy
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import SearchBudget, SearchConfig
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import AnnealingConfig
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.environment import (
    DELTA_SOFT_FEATURES, MOVE_FEATURES, OBSERVATION_SCHEMA, SOFT_FEATURES, STATE_FEATURES,
    TopologyEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.inference import SoftObservationRefiner
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import Policy, PPOTrainer
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.search import AnnealedTopologyRefiner
from project.ml.layout_refinement.experiments.versions.v010_soft_observation import train
from project.scripts.experiment_store import sha256


def constrained_fixture():
    layout = np.array([[0., 0., 1., 1.], [1., 0., 1., 1.],
                       [3., 0., 1., 2.], [5., 0., 2., 1.]])
    flags = np.zeros((4, 5), dtype=int)
    flags[0, 4] = 1
    flags[1, 4] = 2
    flags[:3, 3] = 1
    flags[2:, 2] = 1
    problem = ProblemInput.from_solve(4, [1., 1., 2., 2.], [], [], [], flags)
    return problem, layout


class ObservationTests(unittest.TestCase):
    def test_exact_boundary_grouping_mib_counts_and_common_denominator(self):
        problem, layout = constrained_fixture()
        env = TopologyEnvironment(problem, layout, 2.)
        # Two Boundary blocks, a three-member Grouping, a two-member MIB: D=5.
        # One missed Boundary, two contact components, two distinct MIB shapes.
        np.testing.assert_allclose(env.soft_features(layout), [.2, .2, .2, .6])
        obs = env.features(env.initial, 0.)
        self.assertEqual(len(obs), 13)
        self.assertEqual(obs[STATE_FEATURES.index("boundary_miss")], .5)
        joined = layout.copy()
        joined[2, 0] = 2.
        np.testing.assert_allclose(env.soft_features(joined), [.2, 0., .2, .4])
        matched = layout.copy()
        matched[3, 2:] = [1., 2.]
        np.testing.assert_allclose(env.soft_features(matched), [.2, .2, 0., .4])

    def test_candidates_preserve_legacy_menu_and_expose_exact_soft_deltas(self):
        problem, layout = constrained_fixture()
        new, old = TopologyEnvironment(problem, layout, 2.), OldEnvironment(problem, layout, 2.)
        obs, moves, options = new.choices(new.initial, 0, 8, 64, np.random.default_rng(71), lambda: False)
        old_obs, old_moves, old_options = old.choices(old.initial, 0, 8, 64, np.random.default_rng(71), lambda: False)
        np.testing.assert_array_equal(obs[:9], old_obs)
        np.testing.assert_array_equal(moves[:, [MOVE_FEATURES.index(n) for n in OLD_MOVES]], old_moves)
        self.assertEqual([a for a, _ in options], [a for a, _ in old_options])
        self.assertEqual(moves.shape, (len(options), 36))
        for row, (_, state), (_, old_state) in zip(moves, options, old_options):
            np.testing.assert_array_equal(state.raw, old_state.raw)
            np.testing.assert_allclose(row[[MOVE_FEATURES.index(n) for n in SOFT_FEATURES]], [.2, .2, .2, .6])
            expected = new.soft_features(state.raw) - [.2, .2, .2, .6]
            np.testing.assert_allclose(row[[MOVE_FEATURES.index(n) for n in DELTA_SOFT_FEATURES]], expected)

    def test_no_soft_constraints_are_finite_zero(self):
        problem, layout = constrained_fixture()
        problem = ProblemInput.from_solve(4, problem.area_targets, [], [], [], np.zeros((4, 5)))
        env = TopologyEnvironment(problem, layout, 2.)
        np.testing.assert_array_equal(env.soft_features(layout), np.zeros(4))
        _, moves, _ = env.choices(env.initial, 0, 8, 8, np.random.default_rng(4), lambda: False)
        self.assertTrue(np.isfinite(moves).all())
        np.testing.assert_array_equal(moves[:, [MOVE_FEATURES.index(n) for n in SOFT_FEATURES + DELTA_SOFT_FEATURES]], 0.)


class PolicyTests(unittest.TestCase):
    def test_explicit_migration_preserves_outputs_and_strict_checkpoint_versions(self):
        old = OldPolicy(19)
        new = Policy.from_legacy(old)
        rng = np.random.default_rng(81)
        old_state, old_moves = rng.normal(size=9), rng.normal(size=(8, 28))
        state, moves = rng.normal(size=13), rng.normal(size=(8, 36))
        state[[STATE_FEATURES.index(n) for n in OLD_STATE]] = old_state
        moves[:, [MOVE_FEATURES.index(n) for n in OLD_MOVES]] = old_moves
        np.testing.assert_allclose(new.distribution(moves)[1], old.distribution(old_moves)[1], atol=1e-14)
        self.assertAlmostEqual(new.value(state), old.value(old_state), places=13)
        self.assertEqual(sum(v.size for v in new.parameters.values()), 1273)
        with tempfile.TemporaryDirectory() as folder:
            legacy, current = Path(folder) / "old.npz", Path(folder) / "new.npz"
            old.save(legacy)
            digest = sha256(legacy)
            new.save(current)
            with self.assertRaisesRegex(ValueError, "migrate v1 explicitly"):
                Policy.load(legacy)
            with self.assertRaises(ValueError):
                OldPolicy.load(current)
            restored = Policy.load(current)
            np.testing.assert_array_equal(restored.distribution(moves)[1], new.distribution(moves)[1])
            with self.assertRaises(FileExistsError):
                restored.save(current)
            self.assertEqual(digest, sha256(legacy))

    def test_new_input_gradients_match_finite_differences(self):
        from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ppo import Transition
        rng = np.random.default_rng(23)
        policy = Policy.from_legacy(OldPolicy(14))
        state, moves = rng.normal(size=13), rng.normal(size=(8, 36))
        logp = policy.distribution(moves)[1][2]
        item = Transition(state, moves, 2, logp, policy.value(state), .1)
        trainer = PPOTrainer(policy)
        grads = {name: np.zeros_like(p) for name, p in policy.parameters.items()}
        trainer._gradient(grads, item, .7, -.3)

        def loss():
            _, lp, prob = policy.distribution(moves)
            return -.7 * np.exp(lp[2] - logp) + trainer.entropy * (prob @ lp) + .25 * (policy.value(state) + .3) ** 2

        for name, index in (("actor_w", (MOVE_FEATURES.index(SOFT_FEATURES[1]), 2)),
                            ("actor_w", (MOVE_FEATURES.index(DELTA_SOFT_FEATURES[1]), 2)),
                            ("critic_w", (STATE_FEATURES.index(SOFT_FEATURES[-1]), 2))):
            values = policy.parameters[name]
            original = values[index]
            values[index] = original + 1e-6
            high = loss()
            values[index] = original - 1e-6
            low = loss()
            values[index] = original
            self.assertAlmostEqual(grads[name][index], (high - low) / 2e-6, places=7)


class IntegrationTests(unittest.TestCase):
    def test_training_and_sparse_inference_share_observations_and_raw_transitions(self):
        problem, initial = synthetic_case(8, 31)
        policy = Policy.from_legacy(OldPolicy(7))
        config = SearchConfig(steps_per_episode=2, patience=0, candidate_limit=4, size_trials=1)
        annealing = AnnealingConfig(proposals=8, lp_trials=3)
        budget = SearchBudget(max_steps=4, max_episodes=2, max_geometry_calls=100, max_seconds=60, seed=29)
        snapshots = []
        choose = policy.choose

        def capture(obs, moves, rng):
            snapshots.append((obs.copy(), moves.copy()))
            return choose(obs, moves, rng)

        with patch.object(policy, "choose", side_effect=capture):
            trained, path, _ = AnnealedTopologyRefiner(policy, config, annealing=annealing).collect(problem, initial, budget)
            training_observations = snapshots[:]
            snapshots.clear()
            inferred = SoftObservationRefiner(policy, config, annealing=annealing).refine(problem, initial, budget)
        self.assertEqual((len(path), len(training_observations), len(snapshots)), (4, 4, 4))
        for before, after in zip(training_observations, snapshots):
            np.testing.assert_array_equal(before[0], after[0])
            np.testing.assert_array_equal(before[1], after[1])
            self.assertEqual(before[0].shape, (13,))
            self.assertEqual(before[1].shape[1], 36)
        self.assertEqual((trained.evaluations, inferred.evaluations), (5, 3))
        self.assertEqual(inferred.diagnostics["observation_schema"], OBSERVATION_SCHEMA)
        self.assertTrue(check_layout(problem, inferred.layout).is_feasible)
        self.assertLessEqual(inferred.best_cost, inferred.initial_cost)
        with self.assertRaisesRegex(ValueError, "migrate v1 explicitly"):
            SoftObservationRefiner(OldPolicy(7))

    def test_training_cli_migrates_then_learns_new_inputs_and_reloads(self):
        problem, initial = synthetic_case(8, 71)

        class Cases:
            data = [None]
            source = dict(version="fixture", split="training", split_audit_sha256="fixture")

            def __init__(self, root, split):
                self.asserted_split = split
                if split != "training":
                    raise AssertionError("training only")

            def next(self, rng):
                return problem, initial

        config = SearchConfig(steps_per_episode=2, size_trials=1, patience=0)
        annealing = AnnealingConfig(proposals=8, lp_trials=3)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "manifest.json").write_text("{}", encoding="utf-8")
            parent, output = folder / "parent.npz", folder / "trained.npz"
            OldPolicy(7).save(parent, dict(search_config=asdict(config), annealing_config=asdict(annealing)))
            digest = sha256(parent)
            with patch("project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo.cases.LazyGroupFlowCases", Cases), redirect_stdout(StringIO()):
                train.main(["--internal-data", str(folder), "--init-checkpoint", str(parent),
                            "--output", str(output), "--updates", "2", "--cases-per-update", "1",
                            "--episodes", "1", "--seconds-per-evaluation", "10"])
            policy = Policy.load(output)
            self.assertEqual(policy.metadata["observation_schema"], OBSERVATION_SCHEMA)
            self.assertEqual(policy.metadata["init_checkpoint_format"], "ecbl_ppo/v1")
            self.assertEqual(sum(h["transitions"] for h in policy.metadata["history"]), 4)
            self.assertGreater(policy.metadata["history"][-1]["new_actor_input_change"], 0.)
            self.assertGreater(policy.metadata["history"][-1]["new_critic_input_change"], 0.)
            refiner = SoftObservationRefiner.from_checkpoint(output)
            self.assertEqual(refiner.policy.format, "ecbl_ppo/v2")
            self.assertEqual(sha256(parent), digest)


if __name__ == "__main__":
    unittest.main()

"""ECBL paper fixtures, score isolation, budgets and genuine on-policy PPO updates."""

from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

from project.ml.layout_refinement.geometry import InputObjective, ProblemInput, check_layout
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo import search, sizing
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.cases import synthetic_case
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ecbl import ECBL, Decoder, Incompatible
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.environment import TopologyEnvironment
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ppo import (
    Policy, PPOTrainer, Transition, advantages,
)
from project.ml.layout_refinement.search import InitialPlacement, SearchBudget, SearchConfig, TopologyRefiner


def pinwheel():
    # Real a,b,c,d; center is the positive-area empty room in Dong et al., Fig. 5.
    layout = np.array([[0., 1, 1, 2], [2, 0, 1, 2], [1, 2, 2, 1], [0, 0, 2, 1]])
    problem = ProblemInput(4, layout[:, 2:].prod(axis=1), [[0, 1, 2]], [], [], np.zeros((4, 5)))
    return problem, layout


class ECBLTests(unittest.TestCase):
    def test_paper_figures_5_6_round_trip_with_positive_area_empty_room(self):
        problem, raw = pinwheel()
        expected = ((3, 0, "FB", 1, 2), "0110", "001010")
        self.assertEqual(ECBL.from_layout(raw, 1).to_lists(), expected)
        t = ECBL.from_lists(*expected)
        rooms, decoded = Decoder(t, problem).fixed_rooms(raw[:, 2:], raw[:, :2])
        np.testing.assert_equal(decoded, raw)
        np.testing.assert_equal(rooms.rooms[4], [1, 1, 1, 1])
        self.assertEqual(len(rooms.block_sizes), 4)
        self.assertTrue(check_layout(problem, decoded, rooms).is_feasible)

    def test_published_nine_slot_encoding(self):
        problem, raw = pinwheel()
        example = ((3, "FB", 0, "FB", "FB", 1, "FB", "FB", 2), "10011001", "010010100100")
        t = ECBL.from_lists(*example)
        self.assertEqual(t.to_lists(), example)
        rooms, out = Decoder(t, problem).fixed_rooms(raw[:, 2:], raw[:, :2])
        self.assertTrue(check_layout(problem, out, rooms).is_feasible)
        self.assertEqual(len(rooms.rooms), 9)

    def test_inactive_trailing_fb_and_reversible_activation(self):
        p, r = pinwheel()
        t = ECBL.from_layout(r, 2)
        self.assertEqual(len(t.order), 8)
        self.assertEqual(t.active_count, 5)
        pair = ("swap_fb", 4, 5)
        self.assertIn(pair, t.edits(p))
        moved = t.edited(pair)
        self.assertEqual(moved.active_count, 6)
        self.assertEqual(moved.edited(("swap_fb", 5, 4)).to_lists(), t.to_lists())
        self.assertEqual(len(Decoder(t, p).fixed_rooms(r[:, 2:], r[:, :2])[0].rooms), 5)

    def test_extension_never_truncates_rooms_needed_by_an_initial_partition(self):
        _, raw = pinwheel()
        self.assertEqual(len(ECBL.from_layout(raw, 1).order), 5)

    def test_invalid_symbols_runs_and_frontier_overflow(self):
        for args in [((1, 1), "0", "0"), ((0, 1), "3", "0"),
                     ((0, 1), "0", "01"), ((0, 1), "0", "10")]:
            with self.assertRaises(ValueError):
                ECBL.from_lists(*args)

    def test_absolute_anchor_can_rule_out_a_structurally_valid_move(self):
        p = ProblemInput(2, [1, 1], [], [], [], [[0, 0, 0, 0, 0], [0, 1, 0, 0, 0]],
                         [[-1]*4, [0, 0, 1, 1]])
        t = ECBL.from_lists((0, 1), "1", "0")
        with self.assertRaises(Incompatible):
            Decoder(t, p).decode(np.ones((2, 2)), np.zeros((2, 2)))

    def test_geometry_and_masks_for_different_real_and_false_block_counts(self):
        for n in (3, 8, 21):
            p, initial = synthetic_case(n, n)
            env = TopologyEnvironment(p, initial.layout, 2.)
            _, _, options = env.choices(env.initial, 0, 4, 8, np.random.default_rng(13), lambda: False)
            self.assertTrue(options)
            anchor = p.constraints[:, 1] != 0
            for _, state in options:
                rooms, raw = state.decoder.fixed_rooms(env.sizes, state.raw[:, :2])
                self.assertTrue(check_layout(p, raw, rooms).is_feasible)
                np.testing.assert_equal(state.raw[anchor], p.target_positions[anchor])
                self.assertFalse(state.raw.flags.writeable)


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.p, self.placement = synthetic_case(7, 31)
        self.b = SearchBudget(max_steps=6, max_episodes=5, max_geometry_calls=100,
                              max_seconds=30, geometry_max_seconds=5, seed=9)
        self.config = SearchConfig(steps_per_episode=3, patience=0, candidate_limit=6, size_trials=3)
        self.runner = TopologyRefiner(Policy(11), self.config)

    def test_actual_dense_and_sparse_schedule_and_rewards(self):
        scored = []
        def evaluate(env, state, *args):
            result = sizing.evaluate_sizes(env, state, *args)
            scored.append((state.topology.to_lists(), result.cost))
            return result
        original = self.placement.layout.copy()
        with patch.object(search, "evaluate_sizes", side_effect=evaluate):
            trained, path, bootstrap = self.runner.collect(self.p, self.placement, self.b)
            train_scores = scored.copy()
            scored.clear()
            inferred = self.runner.refine(self.p, self.placement, self.b)
        self.assertEqual((trained.steps, trained.episodes, trained.evaluations), (6, 2, 7))
        self.assertEqual((inferred.steps, inferred.episodes, inferred.evaluations), (6, 2, 2))
        self.assertEqual(trained.geometry_calls, 21)
        self.assertEqual(inferred.geometry_calls, 6)
        self.assertEqual(bootstrap, 0.)
        np.testing.assert_allclose([t.reward for t in path], -np.diff([x[1] for x in train_scores]))
        self.assertAlmostEqual(sum(t.reward for t in path), train_scores[0][1] - train_scores[-1][1])
        self.assertEqual(scored, [train_scores[3], train_scores[6]])
        self.assertEqual(trained.best_cost, inferred.best_cost)
        self.assertTrue(check_layout(self.p, inferred.layout).is_feasible)
        self.assertAlmostEqual(InputObjective(self.p).measure(inferred.layout)[0], inferred.best_cost)
        np.testing.assert_equal(original, self.placement.layout)

    def test_optimized_sizes_positions_and_scores_never_enter_the_next_step(self):
        p, raw = pinwheel()
        refiner = self.runner
        log = []
        original = TopologyEnvironment.choices
        def choices(env, state, *args):
            log.append((state.topology.to_lists(), state.raw.copy()))
            return original(env, state, *args)
        def score(env, state, *args):
            # A distinct, hard-legal optimized shape and placement for this isolation test.
            sizes = state.raw[:, 2:] * [1.25, .8]
            rooms, layout = state.decoder.fixed_rooms(sizes, state.raw[:, :2])
            self.assertTrue(check_layout(p, layout, rooms).is_feasible)
            return sizing.Evaluation(layout, env.objective.measure(layout)[0], 1, 1, 1)
        with patch.object(TopologyEnvironment, "choices", choices), patch.object(search, "evaluate_sizes", score):
            refiner.collect(p, InitialPlacement(raw), self.b)
            training = log.copy()
            log.clear()
            refiner.refine(p, InitialPlacement(raw), self.b)
        self.assertEqual(len(log), 6)
        for (topo_a, raw_a), (topo_b, raw_b) in zip(training, log):
            self.assertEqual(topo_a, topo_b)
            np.testing.assert_array_equal(raw_a, raw_b)
            np.testing.assert_array_equal(raw_b[:, 2:], raw[:, 2:])
        self.assertNotEqual(log[3][0], log[0][0])

    def test_failed_evaluations_cost_steps_and_stop_only_at_endpoints(self):
        runner = TopologyRefiner(Policy(0), replace(self.config, patience=2, steps_per_episode=2))
        with patch.object(search, "evaluate_sizes", return_value=sizing.Evaluation(calls=1, failures=1)):
            dense, path, _ = runner.collect(self.p, self.placement, self.b)
            sparse = runner.refine(self.p, self.placement, self.b)
        self.assertEqual((dense.steps, dense.evaluations, sparse.steps, sparse.evaluations), (4, 5, 4, 2))
        self.assertEqual(sparse.stop_reason, "stagnation")
        self.assertTrue(all(t.reward == -self.config.failure_penalty for t in path))
        np.testing.assert_equal(sparse.layout, self.placement.layout)

    def test_native_solver_error_is_recorded_without_rolling_back_topology(self):
        failed = types.SimpleNamespace(status="error", diagnostics={"lp_calls": 1, "error": "solver fixture"})
        with patch.object(sizing, "optimize_geometry", return_value=failed):
            out, path, _ = self.runner.collect(self.p, self.placement, self.b)
        self.assertEqual(len(path), self.b.max_steps)
        self.assertEqual(out.diagnostics["failure_reasons"]["error"], out.lp_calls)
        self.assertEqual(out.diagnostics["last_geometry_error"], "solver fixture")
        np.testing.assert_equal(out.layout, self.placement.layout)

    def test_partial_last_episode_and_global_call_cap(self):
        result = self.runner.refine(self.p, self.placement, replace(self.b, max_steps=5))
        self.assertEqual((result.steps, result.evaluations, result.stop_reason), (5, 2, "max_steps"))
        result = self.runner.refine(self.p, self.placement, replace(self.b, max_geometry_calls=4))
        self.assertEqual((result.geometry_calls, result.evaluations, result.stop_reason),
                         (4, 2, "max_geometry_calls"))
        self.assertLessEqual(result.best_cost, result.initial_cost)

    def test_early_sampling_cutoff_bootstraps_only_from_raw_state(self):
        with patch.object(self.runner.policy, "value", return_value=3.25):
            result, path, bootstrap = self.runner.collect(self.p, self.placement, self.b, sample_steps=4)
        self.assertEqual((len(path), result.episodes, bootstrap), (4, 1, 3.25))
        self.assertEqual(result.stop_reason, "rollout_truncated")
        self.assertAlmostEqual(advantages(path, bootstrap, 1., 1.)[0],
                               sum(t.reward for t in path) + bootstrap - path[0].value)

    def test_invalid_and_zero_budget_initial_and_empty_case(self):
        p, r = pinwheel()
        with patch.object(search, "evaluate_sizes", side_effect=AssertionError):
            out = self.runner.refine(p, InitialPlacement(r), replace(self.b, max_seconds=0.))
            self.assertEqual((out.stop_reason, out.steps, out.geometry_calls), ("zero_budget", 0, 0))
            self.assertFalse(np.shares_memory(out.layout, r))
            empty = ProblemInput(0, [], [], [], [], np.empty((0, 5)))
            out = self.runner.refine(empty, InitialPlacement([]), self.b)
            self.assertEqual(out.layout.shape, (0, 4))
        r[0] = r[1]
        with self.assertRaises(ValueError):
            self.runner.refine(p, InitialPlacement(r), self.b)

    def test_explicit_stage_one_handoff_topology(self):
        p, r = pinwheel()
        s, l, t = ECBL.from_layout(r).to_lists()
        payload = dict(schema_version=1, layout=r, producer={"version": "fixture"},
                       topology=dict(encoding="ecbl/v1", S=s, L=l, T=t))
        result = self.runner.refine(p, payload, self.b)
        self.assertEqual(result.steps, 6)
        self.assertEqual(result.diagnostics["encoding"], "ecbl/v1")

    def test_geometry_trials_redecode_and_preserve_rigid_and_equal_area_mib(self):
        p, r = pinwheel()
        flags = p.constraints.copy()
        flags[0, 0] = 1
        flags[[1, 2], 2] = 1
        p = ProblemInput(4, p.area_targets, [], [], [], flags, r)
        env = TopologyEnvironment(p, r, 2.)
        tried = []
        native = sizing.optimize_geometry
        def record(problem, rooms, warm, *args):
            tried.append((rooms.block_sizes.copy(), rooms.rooms.copy()))
            return native(problem, rooms, warm, *args)
        import time
        with patch.object(sizing, "optimize_geometry", side_effect=record):
            e = sizing.evaluate_sizes(env, env.initial, replace(self.config, size_trials=12),
                                      12, time.perf_counter()+30, 5., 0)
        self.assertEqual(len(tried), e.calls)
        self.assertTrue(any(not np.array_equal(rooms, tried[0][1]) for _, rooms in tried))
        self.assertTrue(any(np.array_equal(sizes[1], sizes[2]) for sizes, _ in tried))
        for sizes, rooms in tried:
            np.testing.assert_allclose(sizes.prod(axis=1), p.area_targets)
            np.testing.assert_equal(sizes[0], r[0, 2:])


class PPOTests(unittest.TestCase):
    def test_actor_gradient_matches_finite_differences(self):
        from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.environment import (
            MOVE_FEATURES, STATE_FEATURES,
        )
        rng = np.random.default_rng(12)
        policy = Policy(4)
        moves = rng.normal(size=(3, len(MOVE_FEATURES)))
        state = rng.normal(size=len(STATE_FEATURES))
        old = policy.distribution(moves)[1][1]
        t = Transition(state, moves, 1, old, policy.value(state), .1)
        trainer = PPOTrainer(policy)
        g = {k: np.zeros_like(v) for k, v in policy.parameters.items()}
        trainer._gradient(g, t, -.7, 1.1)
        def loss():
            _, logp, prob = policy.distribution(moves)
            return (.7*np.exp(logp[1]-old) + trainer.entropy*(prob @ logp)
                    + .25*(policy.value(state)-1.1)**2)
        for k, index in (("actor_w", (2, 1)), ("actor_out", (1,)), ("critic_w", (3, 1)),
                         ("critic_out", (1,)), ("critic_offset", (0,))):
            param = policy.parameters[k]
            start = param[index]
            param[index] = start + 1e-6
            plus = loss()
            param[index] = start - 1e-6
            minus = loss()
            param[index] = start
            self.assertAlmostEqual(g[k][index], (plus-minus)/2e-6, places=7)

    def test_actual_update_actor_critic_and_reload_new_checkpoint_only(self):
        p, init = synthetic_case(6, 534)
        model = Policy(91)
        config = SearchConfig(steps_per_episode=2, patience=0, size_trials=2)
        runner = TopologyRefiner(model, config)
        budget = SearchBudget(max_steps=6, max_seconds=30)
        _, path, bootstrap = runner.collect(p, init, budget)
        initial = {k: v.copy() for k, v in model.parameters.items()}
        metrics = PPOTrainer(model).update([(path, bootstrap)], batch_size=2)
        self.assertEqual(metrics["transitions"], 6)
        for name in ("actor_w", "critic_w"):
            self.assertFalse(np.array_equal(initial[name], model.parameters[name]))
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/"policy.npz"
            model.save(file, dict(search_config=vars(config)))
            restored = TopologyRefiner.from_checkpoint(file)
            self.assertEqual(restored.config, config)
            np.testing.assert_equal(model.distribution(path[0].moves)[1],
                                    restored.policy.distribution(path[0].moves)[1])
            with self.assertRaises(FileExistsError):
                model.save(file)

    def test_clipped_branch_zero_actor_gradient_and_gae_across_rounds(self):
        model = Policy(0)
        from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.environment import (
            MOVE_FEATURES, STATE_FEATURES,
        )
        state = np.ones(len(STATE_FEATURES))
        moves = np.stack((np.ones(len(MOVE_FEATURES)), np.zeros(len(MOVE_FEATURES))))
        logp = model.distribution(moves)[1][0]
        trainer = PPOTrainer(model, entropy=0.)
        t = Transition(state, moves, 0, logp-np.log(1.5), 0., 1.)
        grads = {k: np.zeros_like(v) for k, v in model.parameters.items()}
        clipped, _ = trainer._gradient(grads, t, 1., 1.)
        self.assertTrue(clipped)
        self.assertFalse(grads["actor_w"].any())
        np.testing.assert_equal(advantages([t]*4, 0., gamma=1., gae_lambda=1.), [4, 3, 2, 1])


class IntegrationTests(unittest.TestCase):
    def test_seven_input_adapter_with_stage_one_fixture_and_real_stage_two(self):
        problem, init = synthetic_case(7, 31)
        root = Path(__file__).resolve().parents[1]
        adapter = root/"ml/initial_placement/experiments/versions/v023_topology_ppo/my_optimizer.py"
        key = "project.ml.initial_placement.experiments.versions.v020_refined_reference.my_optimizer"

        class StageOneFixture:
            def __init__(self, verbose):
                self.device = types.SimpleNamespace(type="cpu")
            def solve(self, *args):
                self.last_diagnostics = {"fixture": True}
                return init.layout if args[0] else []

        with tempfile.TemporaryDirectory() as folder:
            fixture = types.ModuleType(key)
            fixture.MyOptimizer = StageOneFixture
            fixture.CHECKPOINT = Path(folder)/"stage_one_fixture"
            fixture.CHECKPOINT.write_bytes(b"synthetic")
            checkpoint = Path(folder)/"ppo.npz"
            Policy(1).save(checkpoint, dict(search_config=vars(SearchConfig(steps_per_episode=2))))
            with patch.dict(sys.modules, {key: fixture}), patch.dict(os.environ, {"FLOORSET_RL_CHECKPOINT": str(checkpoint)}):
                spec = importlib.util.spec_from_file_location("ecbl_test_entry", adapter)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                actual_paths = module.checkpoint_paths(adapter.parent)
                self.assertEqual(actual_paths["refinement"], checkpoint.resolve())
                actual_paths["stage_one"] = fixture.CHECKPOINT.resolve()
                with patch.object(module, "checkpoint_paths", return_value=actual_paths):
                    opt = module.MyOptimizer()
            opt.search_budget = SearchBudget(max_steps=4, max_seconds=30)
            layout = opt.solve(problem.block_count, problem.area_targets, problem.b2b_connectivity,
                               problem.p2b_connectivity, problem.pins_pos, problem.constraints, problem.target_positions)
            self.assertTrue(check_layout(problem, layout).is_feasible)
            self.assertEqual(opt.last_diagnostics["refinement"]["evaluations"], 2)
            self.assertEqual(opt.last_diagnostics["stage_one"], {"fixture": True})
            self.assertGreaterEqual(opt.last_diagnostics["solve_seconds"], opt.last_diagnostics["stage_one_seconds"])
            self.assertEqual(opt.solve(0, [], [], [], [], np.empty((0, 5))), [])


if __name__ == "__main__":
    unittest.main()

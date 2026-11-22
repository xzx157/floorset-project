"""Reference-layout perturbation and PPO pretrain-to-fine-tune handoff."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.cases import synthetic_case
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.ppo import Policy
from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import (
    SearchBudget, SearchConfig, TopologyRefiner,
)
from project.ml.layout_refinement.experiments.versions.v004_floorset_training import train
from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase, perturb_reference,
)
from project.ml.layout_refinement.geometry import ProblemInput, check_layout
from project.scripts.experiment_store import sha256


class ReferencePerturbationTests(unittest.TestCase):
    def test_reproducible_perturbation_preserves_anchors_dimensions_and_legal_rooms(self):
        problem, original = synthetic_case(8, 71)
        reference = original.layout.copy()
        a, b = [
            perturb_reference(problem, original.layout, np.random.default_rng(41), steps=4, extend_factor=2)
            for _ in range(2)
        ]
        self.assertTrue(check_layout(problem, a.layout).is_feasible)
        self.assertFalse(np.array_equal(a.layout, reference))
        self.assertTrue(1 <= a.producer["perturbations"] <= 4)
        self.assertEqual(a.topology, b.topology)
        np.testing.assert_array_equal(a.layout, b.layout)
        np.testing.assert_array_equal(a.layout[:, 2:], reference[:, 2:])
        anchored = problem.constraints[:, 1] != 0
        np.testing.assert_array_equal(a.layout[anchored], problem.target_positions[anchored])
        np.testing.assert_array_equal(reference, original.layout)

    def test_invalid_and_immovable_references_are_rejected(self):
        problem, initial = synthetic_case(8, 71)
        bad = initial.layout.copy()
        bad[2, 0] = -1
        with self.assertRaisesRegex(RejectedCase, "invalid_reference_layout"):
            perturb_reference(problem, bad, np.random.default_rng(0), steps=4, extend_factor=2)
        flags = problem.constraints.copy()
        flags[:, 1] = 1
        anchored = ProblemInput(problem.block_count, problem.area_targets, problem.b2b_connectivity,
                                problem.p2b_connectivity, problem.pins_pos, flags, initial.layout)
        with self.assertRaisesRegex(RejectedCase, "no_legal_reference_perturbation"):
            perturb_reference(anchored, initial.layout, np.random.default_rng(0), steps=4, extend_factor=2)


class TrainingTests(unittest.TestCase):
    def test_batch_records_unusable_draw_and_uses_valid_trajectory(self):
        problem, initial = synthetic_case(8, 71)
        source = Mock()
        source.next.side_effect = [
            RejectedCase("incompatible_reference_ecbl"),
            ValueError("No nonnegative hard-feasible placement"),
            (problem, initial),
        ]
        args = SimpleNamespace(episodes=1, cases_per_update=1, attempts_per_case=3, seconds=30.)
        runner = TopologyRefiner(Policy(7), SearchConfig(steps_per_episode=2, size_trials=2))
        paths, info = train.collect_batch(source, runner, np.random.default_rng(7), args)
        self.assertEqual((len(paths), len(paths[0][0]), info["attempts"]), (1, 2, 3))
        self.assertEqual(info["skipped_cases"], {"incompatible_reference_ecbl": 1, "v020_no_feasible_placement": 1})

    def test_batch_with_no_usable_start_exits_at_draw_limit(self):
        source = Mock()
        source.next.side_effect = RejectedCase("no_legal_reference_perturbation")
        args = SimpleNamespace(episodes=1, cases_per_update=2, attempts_per_case=3, seconds=30.)
        runner = TopologyRefiner(Policy(7))
        with self.assertRaisesRegex(RuntimeError, "No trainable trajectory in 6 draws"):
            train.collect_batch(source, runner, np.random.default_rng(7), args)
        self.assertEqual(source.next.call_count, 6)

    def test_cli_pretrains_then_fine_tunes_with_parent_weights(self):
        problem, reference = synthetic_case(8, 31)

        class TensorFixture(np.ndarray):
            def float(self):
                return self.astype(np.float32)

        class TrainingDatasetFixture:
            split_audit_sha256 = "fixture-audit"
            indices = [(0, 0)]
            shards = [[
                np.c_[problem.area_targets, problem.constraints][None, ...],
                problem.b2b_connectivity[None, ...],
                problem.p2b_connectivity[None, ...],
                problem.pins_pos[None, ...],
                None,
                reference.layout[None, :, [2, 3, 0, 1]].view(TensorFixture),
                None,
            ]]

            def __len__(self):
                return len(self.indices)

        def mask_geometry(raw, flags):
            np.testing.assert_array_equal(raw, reference.layout)
            np.testing.assert_array_equal(flags, problem.constraints)
            return problem.target_positions

        loader = Mock(return_value=TrainingDatasetFixture())
        data_module = SimpleNamespace(LayoutDataset=loader, allowed_geometry=mask_geometry)
        torch = SimpleNamespace(set_num_threads=Mock())
        stage_one = Mock()

        def initial_layout(*args):
            np.testing.assert_array_equal(args[-1], problem.target_positions)
            return reference.layout

        stage_one.solve.side_effect = initial_layout
        trainer_class = train.PPOTrainer
        starting_weights = []

        def create_trainer(policy, seed, rate):
            starting_weights.append({key: value.copy() for key, value in policy.parameters.items()})
            return trainer_class(policy, seed, rate=rate)

        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix=".tmp-training-", dir=project) as folder:
            root = Path(folder)
            manifest = root / "manifest.json"
            manifest.write_text("{}", encoding="utf-8")
            (root / "split_audit.json").write_text("{}", encoding="utf-8")
            stage_one_weights = root / "v020.pt"
            stage_one_weights.write_bytes(b"stage one fixture")
            model = SimpleNamespace(CHECKPOINT=stage_one_weights, MyOptimizer=Mock(return_value=stage_one))
            modules = {
                "torch": torch,
                "project.ml.initial_placement.transformer_dataset": data_module,
                "project.ml.initial_placement.experiments.versions.v020_refined_reference.my_optimizer": model,
            }
            common = ["--internal-data", str(root), "--updates", "1", "--cases-per-update", "1",
                      "--episodes", "2", "--seconds", "30", "--seed", "173"]
            pretrain = root / "pretrain.npz"
            finetune = root / "finetune.npz"
            with (patch.dict(sys.modules, modules), patch.object(sys, "path", list(sys.path)),
                  patch.object(train, "PPOTrainer", side_effect=create_trainer), redirect_stdout(StringIO())):
                train.main(common + ["--initial-source", "reference", "--perturb-steps", "2",
                                     "--steps-per-episode", "2", "--size-trials", "2",
                                     "--output", str(pretrain)])
                self.assertFalse(model.MyOptimizer.called)
                parent_hash = sha256(pretrain)
                train.main(common + ["--initial-source", "v020", "--init-checkpoint", str(pretrain),
                                     "--learning-rate", "0.001", "--output", str(finetune)])
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    train.main(common + ["--initial-source", "v020", "--init-checkpoint", str(pretrain),
                                         "--output", str(pretrain)])
            self.assertEqual(parent_hash, sha256(pretrain))
            self.assertEqual([call.args for call in loader.call_args_list], [(root, "training")]*2)
            stage_one.solve.assert_called_once()
            saved_pretrain = Policy.load(pretrain)
            loaded = TopologyRefiner.from_checkpoint(finetune)
            for key, param in saved_pretrain.parameters.items():
                np.testing.assert_array_equal(param, starting_weights[1][key])
            for key in ("actor_w", "critic_w"):
                self.assertFalse(np.array_equal(starting_weights[1][key], loaded.policy.parameters[key]))
            self.assertEqual(saved_pretrain.metadata["source"]["dataset_manifest_sha256"], sha256(manifest))
            self.assertEqual(saved_pretrain.metadata["history"][0]["reference_edits"], 2)
            meta = loaded.policy.metadata
            self.assertEqual(meta["init_checkpoint_sha256"], parent_hash)
            self.assertEqual(meta["source"]["checkpoint_sha256"], sha256(stage_one_weights))
            self.assertEqual(meta["source"]["split"], "training")
            self.assertEqual(meta["history"][0]["transitions"], 4)
            self.assertEqual((loaded.config.steps_per_episode, loaded.config.size_trials), (2, 2))
            result = loaded.refine(problem, reference, SearchBudget(max_steps=4, max_seconds=30))
            self.assertTrue(check_layout(problem, result.layout).is_feasible)
            self.assertEqual((result.steps, result.evaluations), (4, 2))


if __name__ == "__main__":
    unittest.main()

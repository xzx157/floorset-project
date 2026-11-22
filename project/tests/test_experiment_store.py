"""Regressions for version selection, immutable code and run retention."""

from pathlib import Path
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from experiment_store import ExperimentStore, fingerprint, sha256


class ExperimentStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT, prefix=".tmp-store-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = ExperimentStore(self.root)
        self.folder = self.root / "experiments/versions/v001"
        self.folder.mkdir(parents=True)
        self.optimizer = self.folder / "my_optimizer.py"
        self.optimizer.write_text("# initial algorithm\n", encoding="utf-8")
        (self.folder / "DESIGN.md").write_text("# Initial design", encoding="utf-8")

    def test_selects_existing_version_in_place_without_copying(self):
        folder, metadata = self.store.prepare(self.optimizer)
        self.assertEqual(folder, self.folder)
        self.assertEqual(metadata["version"], "v001")
        self.assertEqual(metadata["optimizer_sha256"], sha256(self.optimizer))
        self.assertEqual({p.name for p in folder.iterdir()}, {"my_optimizer.py", "DESIGN.md"})
        self.assertEqual(list(folder.parent.iterdir()), [folder])

    def test_refuses_code_changes_after_a_recorded_run(self):
        folder, metadata = self.store.prepare(self.optimizer)
        self.store.start_run(folder, metadata, {"run_id": "first"})
        self.optimizer.write_text("# changed algorithm\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Archived optimizer changed"):
            self.store.prepare(self.optimizer)
        newer = folder.with_name("v002")
        newer.mkdir()
        (newer / "my_optimizer.py").write_bytes(self.optimizer.read_bytes())
        (newer / "DESIGN.md").write_text("# New design", encoding="utf-8")
        self.assertEqual(self.store.prepare(newer / "my_optimizer.py")[1]["version"], "v002")

    def test_refuses_component_changes_after_a_recorded_run(self):
        component = self.folder / "model.py"
        component.write_text("# initial model\n", encoding="utf-8")
        folder, metadata = self.store.prepare(self.optimizer)
        run = self.store.start_run(folder, metadata, {"run_id": "first"})
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["source_sha256"]["model.py"], sha256(component))
        component.write_text("# changed model\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Archived optimizer source files changed"):
            self.store.prepare(self.optimizer)
        component.unlink()
        with self.assertRaisesRegex(ValueError, "Archived optimizer source files changed"):
            self.store.prepare(self.optimizer)

    def test_rejects_paths_outside_the_single_version_convention(self):
        for path in (self.root / "iccad2026contest/my_optimizer.py",
                     self.root.parent / "outside.py", self.folder / "alternative.py",
                     self.folder / "source/my_optimizer.py"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.store.prepare(path)
        (self.folder / "DESIGN.md").unlink()
        with self.assertRaisesRegex(ValueError, "DESIGN.md"):
            self.store.prepare(self.optimizer)

    def test_refuses_checkpoint_changes_after_a_recorded_run(self):
        checkpoint = self.folder / "checkpoints/model.pt"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"original")
        folder, metadata = self.store.prepare(self.optimizer)
        self.store.start_run(folder, metadata, {
            "run_id": "first", "checkpoint_sha256": metadata["checkpoint_sha256"],
        })
        checkpoint.write_bytes(b"retrained")
        with self.assertRaisesRegex(ValueError, "Archived checkpoint changed"):
            self.store.prepare(self.optimizer)

    def test_two_declared_checkpoints_are_both_bound_to_the_run(self):
        (self.folder / "CHECKPOINTS.json").write_text(json.dumps({
            "stage_one": {"path": "first.pt"}, "refinement": {"path": "policy.npz"}}), encoding="utf-8")
        a, b = self.folder/"first.pt", self.folder/"policy.npz"
        a.write_bytes(b"frozen first stage")
        with self.assertRaisesRegex(ValueError, "Missing refinement checkpoint"):
            self.store.prepare(self.optimizer)
        b.write_bytes(b"frozen refinement")
        folder, meta = self.store.prepare(self.optimizer)
        roles = {"stage_one": sha256(a), "refinement": sha256(b)}
        self.assertEqual(meta["checkpoint_sha256"], fingerprint(roles))
        self.assertEqual(meta["checkpoint_sha256_by_role"], roles)
        run = self.store.start_run(folder, meta, {"run_id": "two_stage"})
        self.assertEqual(json.loads((run/"config.json").read_text())["checkpoint_sha256_by_role"], roles)
        a.write_bytes(b"different first stage")
        with self.assertRaisesRegex(ValueError, "Archived checkpoint changed"):
            self.store.prepare(self.optimizer)

    def test_retains_failed_runs_and_previous_measurements(self):
        folder, metadata = self.store.prepare(self.optimizer)
        def run(run_id, passed):
            config = {"run_id": run_id, "case_ids": [0], "seed": 1,
                      "cpu_threads": 2, "comparison_key": fingerprint({"seed": 1})}
            archive = self.store.start_run(folder, metadata, config)
            report = {"pipeline_passed": passed, "total_score": 10,
                      "cases": [{"is_feasible": False, "runtime_seconds": 1}] if passed else []}
            self.store.finish_run(archive, config, report)
            return archive
        first = run("run1", True)
        original = (first / "summary.json").read_bytes()
        old_config = json.loads((first / "config.json").read_text(encoding="utf-8"))
        (folder / "DESIGN.md").write_text("# Added observations", encoding="utf-8")
        second = run("run2", False)
        self.assertEqual((first / "summary.json").read_bytes(), original)
        self.assertNotEqual(old_config["design_sha256"], sha256(folder / "DESIGN.md"))
        self.assertFalse((second / "DESIGN.md").exists())
        index = (self.store.path / "INDEX.md").read_text(encoding="utf-8")
        self.assertIn("run1", index)
        self.assertIn("run2", index)
        self.assertIn("失败", index)
        with self.assertRaises(FileExistsError):
            self.store.start_run(folder, metadata, {"run_id": "run1"})


if __name__ == "__main__":
    unittest.main()

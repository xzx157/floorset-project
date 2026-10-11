"""Regressions for one-file versions, code identity and result retention."""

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
        (ROOT / "reports/manual").mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "reports/manual", prefix="store_test_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.optimizer = self.root / "iccad2026contest/my_optimizer.py"
        self.optimizer.parent.mkdir(parents=True)
        self.optimizer.write_text("# initial algorithm\n", encoding="utf-8")
        self.store = ExperimentStore(self.root)

    def test_changed_working_code_requires_new_version_but_saved_version_survives(self):
        folder, manifest = self.store.prepare(self.optimizer, version="v001")
        original = (folder / "my_optimizer.py").read_bytes()
        self.assertEqual({p.name for p in folder.iterdir()}, {"my_optimizer.py", "DESIGN.md"})
        self.optimizer.write_text("# changed algorithm\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different code"):
            self.store.prepare(self.optimizer, version="v001")
        saved, _ = self.store.prepare(self.optimizer, from_version="v001")
        self.assertEqual((saved / "my_optimizer.py").read_bytes(), original)
        _, newer = self.store.prepare(self.optimizer, version="v002")
        self.assertNotEqual(manifest["optimizer_sha256"], newer["optimizer_sha256"])

    def test_run_fingerprint_detects_archived_algorithm_tampering(self):
        folder, manifest = self.store.prepare(self.optimizer, version="v001")
        self.store.start_run(folder, manifest, {"run_id": "first"})
        (folder / "my_optimizer.py").write_text("# tampered code\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Archived optimizer changed"):
            self.store.prepare(self.optimizer, from_version="v001")

    def test_single_design_and_failed_results_are_retained(self):
        folder, manifest = self.store.prepare(self.optimizer, version="v001", note="design one")
        outputs = self.root / "raw"
        outputs.mkdir()
        def run(run_id, passed):
            config = {"run_id": run_id, "note": "test note", "raw_output": str(outputs),
                      "case_ids": [0], "seed": 1, "cpu_threads": 2,
                      "comparison_key": fingerprint({"seed": 1})}
            archive = self.store.start_run(folder, manifest, config)
            report = {"pipeline_passed": passed, "total_score": 10,
                      "cases": [{"is_feasible": False, "runtime_seconds": 1}] if passed else []}
            self.store.finish_run(archive, config, report, outputs)
            return archive
        first = run("run1", True)
        first_summary = (first / "summary.json").read_bytes()
        first_config = json.loads((first / "config.json").read_text(encoding="utf-8"))
        (folder / "DESIGN.md").write_text("design two", encoding="utf-8")
        second = run("run2", False)
        self.assertFalse((first / "DESIGN.md").exists())
        self.assertFalse((second / "DESIGN.md").exists())
        self.assertEqual((folder / "DESIGN.md").read_text(encoding="utf-8"), "design two")
        self.assertNotEqual(first_config["design_sha256"], sha256(folder / "DESIGN.md"))
        self.assertEqual((first / "summary.json").read_bytes(), first_summary)
        index = (self.store.path / "INDEX.md").read_text(encoding="utf-8")
        self.assertIn("run1", index)
        self.assertIn("run2", index)
        self.assertIn("失败", index)
        self.assertFalse(json.loads((second / "summary.json").read_text(encoding="utf-8"))["pipeline_passed"])

    def test_auto_version_and_path_boundaries(self):
        first, _ = self.store.prepare(self.optimizer)
        again, _ = self.store.prepare(self.optimizer)
        self.assertEqual(first, again)
        with self.assertRaises(ValueError):
            self.store.prepare(self.optimizer, version="../escape")
        with self.assertRaises(ValueError):
            self.store.prepare(self.optimizer, version="nul")
        with self.assertRaises(ValueError):
            self.store.prepare(self.root.parent / "outside.py")

    def test_manually_created_version_can_be_tested_in_place(self):
        folder = self.store.path / "versions/v001"
        folder.mkdir(parents=True)
        (folder / "DESIGN.md").write_text("# My design", encoding="utf-8")
        (folder / "my_optimizer.py").write_bytes(self.optimizer.read_bytes())
        saved, metadata = self.store.prepare(folder / "my_optimizer.py", version="v001")
        self.assertEqual(saved, folder)
        run = self.store.start_run(folder, metadata, {"run_id": "first"})
        self.assertEqual({p.name for p in folder.iterdir()}, {"my_optimizer.py", "DESIGN.md", "runs"})
        self.assertEqual({p.name for p in run.iterdir()}, {"config.json"})


if __name__ == "__main__":
    unittest.main()

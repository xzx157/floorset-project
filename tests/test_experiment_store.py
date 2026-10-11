"""Meaningful regressions for immutable source, design binding and run retention."""

from pathlib import Path
import json
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from experiment_store import ExperimentStore, RUNTIME_FILES, fingerprint


class ExperimentStoreTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "reports/manual").mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "reports/manual", prefix="store_test_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in (*RUNTIME_FILES, "iccad2026contest/my_optimizer.py"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"# saved code: {name}\n", encoding="utf-8")
        self.optimizer = self.root / "iccad2026contest/my_optimizer.py"
        self.store = ExperimentStore(self.root)

    def test_changed_working_code_requires_new_version_but_saved_version_survives(self):
        folder, manifest = self.store.prepare(self.optimizer, version="v001")
        original = (folder / "source/iccad2026contest/my_optimizer.py").read_bytes()
        self.optimizer.write_text("# changed algorithm\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different code"):
            self.store.prepare(self.optimizer, version="v001")
        saved, _ = self.store.prepare(self.optimizer, from_version="v001")
        self.assertEqual((saved / "source/iccad2026contest/my_optimizer.py").read_bytes(), original)
        _, newer = self.store.prepare(self.optimizer, version="v002")
        self.assertNotEqual(manifest["bundle_sha256"], newer["bundle_sha256"])

    def test_included_config_is_frozen_reused_and_checked_for_tampering(self):
        config = self.root / "config.json"
        config.write_text('{"budget": 20}', encoding="utf-8")
        folder, manifest = self.store.prepare(self.optimizer, version="v001", includes=[config])
        self.store.prepare(self.optimizer, version="v001")  # Reuses original include list.
        config.write_text('{"budget": 40}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different code"):
            self.store.prepare(self.optimizer, version="v001")
        (folder / "source/config.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Archived source changed"):
            self.store.prepare(self.optimizer, from_version="v001")

    def test_design_per_run_and_failed_results_are_retained(self):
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
        (folder / "DESIGN.md").write_text("design two", encoding="utf-8")
        second = run("run2", False)
        self.assertIn("design one", (first / "DESIGN.md").read_text(encoding="utf-8"))
        self.assertEqual((second / "DESIGN.md").read_text(encoding="utf-8"), "design two")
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
            self.store.collect(self.optimizer, ["../outside"])


if __name__ == "__main__":
    unittest.main()

"""One design, one optimizer file and run results per algorithm version."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


# Shared official code is fingerprinted for comparisons, never copied per version.
RUNTIME_FILES = (
    "iccad2026contest/iccad2026_evaluate.py", "cost.py", "utils.py", "visualize.py",
    "lite_dataset.py", "lite_dataset_test.py", "liteLoader.py", "litetestLoader.py",
    "prime_dataset.py",
)
RESULT_FILES = ("result.json", "solutions.json", "rescore.json", "diagnostics.json", "run.log")


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def git_state(root):
    def read(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=root,
                                           stderr=subprocess.DEVNULL).decode("utf-8", "replace").strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {"commit": read("rev-parse", "HEAD"), "branch": read("branch", "--show-current"),
            "working_tree_status": read("status", "--porcelain", "--untracked-files=normal")}


def check_name(name):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name):
        raise ValueError("Version name: 1..64 lowercase letters, digits, underscores or hyphens")
    if name in {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
                *(f"lpt{i}" for i in range(1, 10))}:
        raise ValueError("Reserved Windows version name")


class ExperimentStore:
    def __init__(self, root, store=None):
        self.root = Path(root).resolve()
        self.path = Path(store or self.root / "experiments").resolve()

    def verify(self, folder, metadata=None):
        optimizer = folder / "my_optimizer.py"
        if not optimizer.is_file() or not (folder / "DESIGN.md").is_file():
            raise ValueError("A version needs DESIGN.md and my_optimizer.py")
        digest = sha256(optimizer)
        expected = {metadata["optimizer_sha256"]} if metadata else set()
        for config_path in (folder / "runs").glob("*/config.json"):
            config = json.loads(config_path.read_text(encoding="utf-8"))
            recorded = config.get("optimizer_sha256")
            # Read historical baseline records without rewriting their measurements.
            summary = config_path.with_name("summary.json")
            if not recorded and summary.is_file():
                recorded = json.loads(summary.read_text(encoding="utf-8")).get("optimizer_sha256")
            if recorded:
                expected.add(recorded)
        if expected and expected != {digest}:
            raise ValueError("Archived optimizer changed; use a new version or restore it from Git")
        return digest

    def prepare(self, optimizer, version=None, from_version=None, design=None, note=""):
        if from_version:
            check_name(from_version)
            folder = self.path / "versions" / from_version
            digest = self.verify(folder)
            return folder, {"version": from_version, "optimizer_sha256": digest}
        optimizer = Path(optimizer).resolve()
        if not optimizer.is_relative_to(self.root):
            raise ValueError("The optimizer must be inside the repository")
        if not optimizer.is_file() or optimizer.suffix != ".py":
            raise ValueError(f"Missing Python optimizer: {optimizer}")
        if optimizer.stat().st_size > 10 * 1024 * 1024:
            raise ValueError("Optimizer file exceeds 10 MiB")
        digest = sha256(optimizer)
        version = version or f"auto_{digest[:12]}"
        check_name(version)
        folder = self.path / "versions" / version
        metadata = {"version": version, "optimizer_sha256": digest}
        if folder.exists():
            existing = self.verify(folder)
            if existing != digest:
                raise ValueError(f"Version {version} already contains different code; use a new --version")
            if design:
                raise ValueError("--design is only for a new version; edit its DESIGN.md directly")
            return folder, metadata
        design_text = (Path(design).read_text(encoding="utf-8") if design else
                       f"# {version}\n\n## 设计目标\n\n{note or '待填写：本版解决什么问题？'}\n\n"
                       "## 算法与参数\n\n待填写。\n\n## 相对上一版的变化\n\n待填写。\n\n"
                       "## 测试结果与局限\n\n引用 runs/ 下的对应测试结果，并记录观察。\n")
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".snapshot_", dir=folder.parent) as staging:
            staged = Path(staging) / "version"
            staged.mkdir()
            shutil.copyfile(optimizer, staged / "my_optimizer.py")
            (staged / "DESIGN.md").write_text(design_text, encoding="utf-8")
            self.verify(staged, metadata)
            staged.rename(folder)
        return folder, metadata

    def start_run(self, folder, metadata, config):
        run = folder / "runs" / config["run_id"]
        run.mkdir(parents=True, exist_ok=False)
        config.update(version=metadata["version"], optimizer_sha256=metadata["optimizer_sha256"],
                      design_sha256=sha256(folder / "DESIGN.md"))
        save_json(run / "config.json", config)
        return run

    def finish_run(self, run, config, report, output_dir):
        if run.resolve() != output_dir.resolve():
            for name in RESULT_FILES:
                source = output_dir / name
                if source.exists():
                    shutil.copyfile(source, run / name)
        save_json(run / "config.json", config)
        save_json(run / "summary.json", report)
        self.rebuild_index()

    def rebuild_index(self):
        self.path.mkdir(parents=True, exist_ok=True)
        lines = ["# 实验版本与测试索引", "",
                 "每个版本只保留 DESIGN.md、my_optimizer.py 和 runs/；每行对应一次测试。",
                 "点击版本查看方案，点击运行查看 summary.json；同一对比组的成功运行可直接比较。", "",
                 "| 版本 / 设计 | 运行 / 结果 | 样例 | 种子 | 线程 | 流程 | 合法数 | 成本总分 | 求解秒数合计 | 对比组 |",
                 "|---|---|---|---|---|---|---|---|---|---|"]
        for optimizer in sorted((self.path / "versions").glob("*/my_optimizer.py")):
            folder = optimizer.parent
            for config_path in sorted((folder / "runs").glob("*/config.json")):
                config = json.loads(config_path.read_text(encoding="utf-8"))
                summary_path = config_path.with_name("summary.json")
                report = (json.loads(summary_path.read_text(encoding="utf-8"))
                          if summary_path.exists() else {})
                cases = report.get("cases", [])
                passed = report.get("pipeline_passed")
                status = "通过" if passed else ("失败" if report else "未完成")
                feasible = f"{sum(bool(c['is_feasible']) for c in cases)}/{len(cases)}" if passed else "—"
                score = f"{report['total_score']:.6f}" if passed else "—"
                seconds = f"{sum(c['runtime_seconds'] for c in cases):.3f}" if passed else "—"
                version_link = (folder / "DESIGN.md").relative_to(self.path).as_posix()
                run_link = summary_path.relative_to(self.path).as_posix() if report else config_path.relative_to(self.path).as_posix()
                ids = config["case_ids"]
                ids_text = "全部100例" if ids == list(range(100)) else ",".join(map(str, ids))
                lines.append(f"| [{folder.name}]({version_link}) | [{config['run_id']}]({run_link}) | "
                             f"{ids_text} | {config['seed']} | {config['cpu_threads']} | {status} | "
                             f"{feasible} | {score} | {seconds} | {config.get('comparison_key', '—')[:12]} |")
        destination = self.path / "INDEX.md"
        temp = self.path / ".INDEX.tmp"
        temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temp.replace(destination)
        return destination

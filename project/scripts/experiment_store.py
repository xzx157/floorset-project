"""Versioned optimizer sources, designs and run results."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


# Shared official code is fingerprinted for comparisons, never copied per version.
RUNTIME_FILES = (
    "iccad2026contest/iccad2026_evaluate.py", "cost.py", "utils.py", "visualize.py",
    "lite_dataset.py", "lite_dataset_test.py", "liteLoader.py", "litetestLoader.py",
    "prime_dataset.py",
)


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


def checkpoint_paths(folder):
    """Resolve the files the selected solver actually loads."""
    manifest = folder / "CHECKPOINTS.json"
    if not manifest.is_file():
        legacy = folder / "checkpoints/model.pt"
        return {"model": legacy} if legacy.is_file() else {}
    declared = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(declared, dict) or not declared:
        raise ValueError("CHECKPOINTS.json must declare named checkpoint files")
    paths = {}
    for role, record in declared.items():
        override = os.environ.get(record.get("env", "")) if "env" in record else None
        path = Path(override).expanduser() if override else folder / record["path"]
        # Relative overrides always use the version directory, even if the runner changes cwd.
        if override and not path.is_absolute():
            path = folder / path
        paths[role] = path.resolve()
    return paths


def checkpoint_info(folder):
    paths = checkpoint_paths(folder)
    if not paths:
        return {}
    for role, path in paths.items():
        if not path.is_file():
            raise ValueError(f"Missing {role} checkpoint: {path}")
    hashes = {role: sha256(path) for role, path in paths.items()}
    if not (folder/"CHECKPOINTS.json").is_file():
        return {"checkpoint_sha256": hashes["model"]}
    return {"checkpoint_sha256": fingerprint(hashes), "checkpoint_sha256_by_role": hashes}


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
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.path = self.root / "experiments"

    def verify(self, folder, metadata=None, *, weights=None):
        optimizer = folder / "my_optimizer.py"
        if not optimizer.is_file() or not (folder / "DESIGN.md").is_file():
            raise ValueError("A version needs DESIGN.md and my_optimizer.py")
        source_hashes = {path.name: sha256(path) for path in sorted(folder.glob("*.py"))}
        digest = source_hashes["my_optimizer.py"]
        if metadata and metadata.get("source_sha256", source_hashes) != source_hashes:
            raise ValueError("Archived optimizer source files changed; use a new version or restore from Git")
        expected = {metadata["optimizer_sha256"]} if metadata else set()
        expected_checkpoints = set()
        if metadata and "checkpoint_sha256" in metadata:
            expected_checkpoints.add(metadata["checkpoint_sha256"])
        for config_path in (folder / "runs").glob("*/config.json"):
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if config.get("source_sha256", source_hashes) != source_hashes:
                raise ValueError("Archived optimizer source files changed; use a new version or restore from Git")
            recorded = config.get("optimizer_sha256")
            # Read historical baseline records without rewriting their measurements.
            summary = config_path.with_name("summary.json")
            if not recorded and summary.is_file():
                recorded = json.loads(summary.read_text(encoding="utf-8")).get("optimizer_sha256")
            if recorded:
                expected.add(recorded)
            if config.get("checkpoint_sha256"):
                expected_checkpoints.add(config["checkpoint_sha256"])
        if expected and expected != {digest}:
            raise ValueError("Archived optimizer changed; use a new version or restore it from Git")
        if expected_checkpoints:
            weights = checkpoint_info(folder) if weights is None else weights
            if expected_checkpoints != {weights.get("checkpoint_sha256")}:
                raise ValueError("Archived checkpoint changed; restore it or use a new version")
        return source_hashes

    def prepare(self, optimizer):
        """Select the existing version in place; never copy or register code."""
        optimizer = Path(optimizer).resolve()
        versions = (self.path / "versions").resolve()
        folder = optimizer.parent
        if (folder.parent != versions or optimizer.name != "my_optimizer.py"
                or not optimizer.is_relative_to(versions)):
            raise ValueError(f"Expected {versions}/<version>/my_optimizer.py")
        check_name(folder.name)
        if not optimizer.is_file():
            raise ValueError(f"Missing Python optimizer: {optimizer}")
        if optimizer.stat().st_size > 10 * 1024 * 1024:
            raise ValueError("Optimizer file exceeds 10 MiB")
        weights = checkpoint_info(folder)
        source_hashes = self.verify(folder, weights=weights)
        metadata = {"version": folder.name, "optimizer_sha256": source_hashes["my_optimizer.py"]}
        if len(source_hashes) > 1:
            metadata["source_sha256"] = source_hashes
        metadata.update(weights)
        return folder, metadata

    def start_run(self, folder, metadata, config):
        run = folder / "runs" / config["run_id"]
        run.mkdir(parents=True, exist_ok=False)
        config.update(version=metadata["version"], optimizer_sha256=metadata["optimizer_sha256"],
                      design_sha256=sha256(folder / "DESIGN.md"))
        if "source_sha256" in metadata:
            config["source_sha256"] = metadata["source_sha256"]
        for key in ("checkpoint_sha256", "checkpoint_sha256_by_role"):
            if key in metadata:
                config[key] = metadata[key]
        save_json(run / "config.json", config)
        return run

    def finish_run(self, run, config, report):
        save_json(run / "config.json", config)
        save_json(run / "summary.json", report)
        self.rebuild_index()

    def rebuild_index(self):
        self.path.mkdir(parents=True, exist_ok=True)
        lines = ["# 实验版本与测试索引", "",
                 "每行对应一次测试。机器学习版本的本地模型权重另存于 checkpoints/。",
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

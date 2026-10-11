"""Version snapshots and small run archives for test_optimizer.py (stdlib only)."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


RUNTIME_FILES = (
    "iccad2026contest/iccad2026_evaluate.py", "cost.py", "utils.py", "visualize.py",
    "lite_dataset.py", "lite_dataset_test.py", "liteLoader.py", "litetestLoader.py",
    "prime_dataset.py",
)
SKIP_PARTS = {"__pycache__", ".git", ".venv"}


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
    if name.split(".")[0] in {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
                              *(f"lpt{i}" for i in range(1, 10))}:
        raise ValueError("Reserved Windows version name")


class ExperimentStore:
    def __init__(self, root, store=None):
        self.root = Path(root).resolve()
        self.path = Path(store or self.root / "experiments").resolve()

    def relative(self, path):
        resolved = Path(path).resolve()
        try:
            return resolved.relative_to(self.root).as_posix()
        except ValueError:
            raise ValueError(f"Snapshot inputs must be inside the repository: {path}") from None

    def collect(self, optimizer, includes):
        entries = {name: self.root / name for name in RUNTIME_FILES}
        optimizer_entry = self.relative(optimizer)
        if optimizer_entry in entries:
            raise ValueError("The optimizer cannot replace an official runtime file")
        entries[optimizer_entry] = Path(optimizer).resolve()
        for item in includes:
            path = (self.root / item).resolve()
            self.relative(path)
            if not path.exists():
                raise ValueError(f"Missing --include path: {item}")
            candidates = sorted(path.rglob("*")) if path.is_dir() else [path]
            for candidate in candidates:
                relative = self.relative(candidate)
                if candidate.is_file() and candidate.suffix != ".pyc" and not (set(Path(relative).parts) & SKIP_PARTS):
                    entries[relative] = candidate
        for name, path in entries.items():
            if not path.is_file():
                raise ValueError(f"Missing snapshot input: {name}")
            if path.stat().st_size > 10 * 1024 * 1024:
                raise ValueError(f"Snapshot file exceeds 10 MiB: {name}; keep large data/weights external")
        hashes = {name: sha256(path) for name, path in sorted(entries.items())}
        return optimizer_entry, entries, hashes

    def verify(self, version_dir, manifest):
        source = version_dir / "source"
        if not (version_dir / "DESIGN.md").is_file():
            raise ValueError("Archived DESIGN.md is missing; restore it before testing")
        if manifest.get("optimizer_sha256") != manifest["files"].get(manifest["optimizer_entry"]):
            raise ValueError("Optimizer fingerprint does not match the manifest file list")
        actual_names = {p.relative_to(source).as_posix() for p in source.rglob("*")
                        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
        if actual_names != set(manifest["files"]):
            raise ValueError("Archived source file set changed; restore it from Git before testing")
        for name, expected in manifest["files"].items():
            path = (source / name).resolve()
            if not path.is_relative_to(source.resolve()) or sha256(path) != expected:
                raise ValueError(f"Archived source changed: {name}; restore it from Git")
        if fingerprint({"entrypoint": manifest["optimizer_entry"], "files": manifest["files"]}) != manifest["bundle_sha256"]:
            raise ValueError("Version manifest fingerprint is inconsistent")

    def prepare(self, optimizer, version=None, from_version=None, includes=None,
                design=None, note=""):
        if from_version:
            check_name(from_version)
            folder = self.path / "versions" / from_version
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            self.verify(folder, manifest)
            return folder, manifest
        if version:
            check_name(version)
        existing = self.path / "versions" / version if version else None
        old = (json.loads((existing / "manifest.json").read_text(encoding="utf-8"))
               if existing and existing.exists() else None)
        includes = [self.relative(Path(p)) for p in includes] if includes is not None else (
            old["includes"] if old else [])
        entrypoint, entries, hashes = self.collect(optimizer, includes)
        bundle = fingerprint({"entrypoint": entrypoint, "files": hashes})
        version = version or f"auto_{bundle[:12]}"
        folder = self.path / "versions" / version
        if folder.exists():
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            self.verify(folder, manifest)
            if manifest["bundle_sha256"] != bundle:
                raise ValueError(f"Version {version} already contains different code. Use a new --version, "
                                 "or --from-version to test its saved source")
            if design:
                raise ValueError("--design is only for a new version; edit its DESIGN.md for later notes")
            return folder, manifest
        design_text = (Path(design).read_text(encoding="utf-8") if design else
                       f"# {version}\n\n## 设计目标\n\n{note or '待补充：本版本要解决什么问题？'}\n\n"
                       "## 算法与参数\n\n待补充：初始化、搜索、约束处理和主要参数。\n\n"
                       "## 相对上一版本的变化\n\n待补充：代码改动及预期效果。\n\n"
                       "## 验证计划与局限\n\n待补充：样例、种子、搜索预算及已知问题。\n")
        manifest = {
            "schema_version": 1, "version": version,
            "created_at": datetime.now().astimezone().isoformat(),
            "optimizer_entry": entrypoint, "includes": includes,
            "optimizer_sha256": hashes[entrypoint], "bundle_sha256": bundle,
            "files": hashes, "git": git_state(self.root),
        }
        folder.parent.mkdir(parents=True, exist_ok=True)
        # Build a complete snapshot before publishing the version directory.
        with tempfile.TemporaryDirectory(prefix=".snapshot_", dir=folder.parent) as staging:
            staged = Path(staging) / "version"
            staged.mkdir()
            for name, path in entries.items():
                target = staged / "source" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            (staged / "DESIGN.md").write_text(design_text, encoding="utf-8")
            save_json(staged / "manifest.json", manifest)
            self.verify(staged, manifest)
            staged.rename(folder)
        return folder, manifest

    def start_run(self, folder, manifest, config):
        run = folder / "runs" / config["run_id"]
        run.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(folder / "DESIGN.md", run / "DESIGN.md")
        config["design_sha256"] = sha256(run / "DESIGN.md")
        config["version"] = manifest["version"]
        config["bundle_sha256"] = manifest["bundle_sha256"]
        save_json(run / "config.json", config)
        return run

    def finish_run(self, run, config, report, output_dir):
        save_json(run / "config.json", config)
        save_json(run / "summary.json", report)
        diagnostics = output_dir / "diagnostics.json"
        if diagnostics.exists():
            shutil.copyfile(diagnostics, run / diagnostics.name)
        (run / "README.md").write_text(
            f"# {config['version']} / {config['run_id']}\n\n"
            f"备注：{config['note'] or '无'}\n\n"
            "- [本次设计说明](DESIGN.md)\n- [配置与输入指纹](config.json)\n"
            "- [测试摘要](summary.json)\n"
            + ("- [约束诊断](diagnostics.json)\n" if diagnostics.exists() else "")
            + f"\n完整结果/坐标/日志位于本地：`{config['raw_output']}`。\n"
            f"\n对比组：`{config.get('comparison_key', '未生成')}`。\n",
            encoding="utf-8")
        self.rebuild_index()

    def rebuild_index(self):
        self.path.mkdir(parents=True, exist_ok=True)
        lines = ["# 实验版本与测试索引", "",
                 "自动生成；每一行是一次测试，不是新的算法版本。代码快照不覆盖；设计说明由每次运行另存。",
                 "仅同一对比组的成功运行适合直接比较；分数越低越好，先检查合法率。失败或缺数据不参与性能比较。",
                 "对比组包含样例顺序、种子、线程、输入文件、官方评分代码、运行器、Python/依赖与机器。", "",
                 "| 版本 / 设计 | 运行 / 结果 | 样例 | 种子 | 线程 | 流程 | 合法数 | 成本总分 | 求解秒数合计 | 对比组 |",
                 "|---|---|---|---|---|---|---|---|---|---|"]
        for manifest_path in sorted((self.path / "versions").glob("*/manifest.json")):
            folder = manifest_path.parent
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
                run_link = config_path.parent.relative_to(self.path).as_posix() + "/README.md"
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

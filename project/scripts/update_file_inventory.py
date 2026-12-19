"""Build the release inventory from links reachable from the public README."""

import argparse
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

PROJECT = Path(__file__).resolve().parents[1]
README = PROJECT / "README.md"
START = "<!-- release-files:start -->\n```text\n"
END = "\n```\n<!-- release-files:end -->"


def release_files():
    pending = [README]
    visited = set()
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        if path.suffix != ".md":
            continue
        content = path.read_text(encoding="utf-8")
        for href in re.findall(r"\]\(([^)]+)\)", content):
            link = urlsplit(href)
            if link.scheme or link.netloc or not link.path:
                continue
            target = (path.parent / unquote(link.path)).resolve()
            if not target.is_relative_to(PROJECT.parent) or not target.is_file():
                raise ValueError(f"Invalid link in {path.relative_to(PROJECT)}: {href}")
            if target.is_relative_to(PROJECT):
                pending.append(target)
    return sorted(path.relative_to(PROJECT) for path in visited)


def tree(paths):
    root = {}
    for path in paths:
        node = root
        for part in path.parts:
            node = node.setdefault(part, {})

    def lines(node, prefix):
        names = sorted(node, key=lambda name: (not node[name], name))
        for i, name in enumerate(names):
            last = i == len(names) - 1
            branch = "└── " if last else "├── "
            yield prefix + branch + name + ("/" if node[name] else "")
            yield from lines(node[name], prefix + ("    " if last else "│   "))

    return "\n".join(["project/", *lines(root, "")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the inventory is stale")
    args = parser.parse_args()
    content = README.read_text(encoding="utf-8")
    start = content.index(START) + len(START)
    end = content.index(END, start)
    files = release_files()
    updated = content[:start] + tree(files) + content[end:]
    if updated != content:
        if args.check:
            raise SystemExit("README inventory is stale. Run update_file_inventory.py.")
        README.write_text(updated, encoding="utf-8", newline="\n")
    print(f"Checked {len(files)} release files.")


if __name__ == "__main__":
    main()

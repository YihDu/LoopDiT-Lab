#!/usr/bin/env python3
"""Repository hygiene and protected-path guard for LoopDiT-Lab."""
from __future__ import annotations

import argparse
import fnmatch
import subprocess
import sys
from pathlib import Path
from typing import Sequence

PROTECTED_PATHS = [
    "AGENTS.md",
    "scripts/guard.py",
    "samplers.py",
    "loopdit/evaluation/metrics.py",
    "loopdit/evaluation/probes.py",
    "configs/base_setting.yaml",
    "docs/ASSETS.json",
    "docs/UPSTREAMS.lock.json",
]

FORBIDDEN_STEMS = {"TODO", "NOTES", "PLAN", "PROGRESS"}


def is_protected(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./")
    return any(fnmatch.fnmatch(norm, pat) for pat in PROTECTED_PATHS)


def check_paths(changed_paths: Sequence[str], *, allow_protected: bool = False) -> list[str]:
    violations: list[str] = []
    for raw in changed_paths:
        norm = raw.replace("\\", "/").lstrip("./")
        if not norm:
            continue
        stem = Path(norm).stem.upper()
        if stem in FORBIDDEN_STEMS:
            violations.append(f"Forbidden scratch filename: {norm}")
        if not allow_protected and is_protected(norm):
            violations.append(f"Protected path modified without approval flag: {norm}")
    return violations


def git_changed_files(repo_root: Path, base_ref: str | None = None) -> list[str]:
    if base_ref:
        cmd = ["git", "-C", str(repo_root), "diff", "--name-only", f"{base_ref}...HEAD"]
    else:
        cmd = ["git", "-C", str(repo_root), "status", "--porcelain"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return []
    files: list[str] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        if base_ref:
            files.append(line.strip())
        else:
            # porcelain format: XY path (or XY old -> new)
            entry = line[3:].strip()
            if " -> " in entry:
                entry = entry.split(" -> ", 1)[1].strip()
            files.append(entry)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Check LoopDiT-Lab protected paths and repo hygiene.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--base", type=str, default=None, help="Optional git base ref (e.g. origin/main).")
    parser.add_argument("--allow-protected", action="store_true", help="Acknowledge explicit human approval for protected paths.")
    args = parser.parse_args()

    changed = git_changed_files(args.repo_root, base_ref=args.base)
    violations = check_paths(changed, allow_protected=args.allow_protected)
    if violations:
        print("GUARD FAILED:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        sys.exit(1)
    print(f"GUARD PASS ({len(changed)} changed files checked)")


if __name__ == "__main__":
    main()

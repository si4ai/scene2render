"""Scan repository files for personal info, local paths, and secrets.

Prints one line per finding: "- <kind> in <path>". Never prints the match.
Exit 0 when clean, 1 when anything is found.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

SKIP_DIRS = {".git", ".venv", "__pycache__", "dist", "build", ".pytest_cache"}
SKIP_SUFFIX = {".png", ".jpg", ".pyc", ".whl", ".gz", ".zip"}

PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@(?!example\.(?:com|org|net)\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "home path": re.compile(r"(?:/ho" + r"me/|/Users/|[A-Za-z]:\\Users\\)(?!<)[A-Za-z0-9._-]+"),
    "secret": re.compile(r"(?:gh[pousr]_|github_pat_|AKIA[0-9A-Z]{12,}|xox[abp]-)[A-Za-z0-9_]{8,}"),
    "pem": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
NOREPLY = re.compile(r"@users\.noreply\.github\.com$")


def iter_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info")]
        for name in filenames:
            p = Path(dirpath) / name
            if p.suffix.lower() in SKIP_SUFFIX:
                continue
            if p.name == ".git":
                continue
            yield p


def tracked(root: Path) -> list[Path] | None:
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    names = [n for n in out.stdout.decode("utf-8").split("\0") if n]
    return [root / n for n in names] if names else None


def scan_text(text: str, deny: list[str]) -> list[str]:
    kinds = []
    if text.startswith("\ufeff"):
        kinds.append("byte-order mark")
    for kind, pat in PATTERNS.items():
        for m in pat.finditer(text):
            if kind == "email" and NOREPLY.search(m.group(0)):
                continue
            kinds.append(kind)
            break
    low = text.lower()
    if any(d and d.lower() in low for d in deny):
        kinds.append("deny-list")
    return kinds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    deny_path = os.environ.get("SCENE2RENDER_HYGIENE_DENYLIST")
    deny: list[str] = []
    if deny_path and Path(deny_path).is_file():
        deny = [l.strip() for l in Path(deny_path).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    files = tracked(root)
    if files is None:
        files = list(iter_files(root))
    findings = []
    for p in files:
        if not p.is_file() or p.suffix.lower() in SKIP_SUFFIX:
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(root).parts[:-1]):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for kind in scan_text(text, deny):
            findings.append(f"- {kind} in {p.relative_to(root).as_posix()}")
    for line in findings:
        print(line)
    if findings:
        return 1
    print("hygiene: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())

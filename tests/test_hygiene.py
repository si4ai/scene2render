"""The repository passes the hygiene scanner, and planted files fail it visibly."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCANNER = ROOT / "tools" / "hygiene.py"

PLANTED = {
    "email": "contact: jane.doe" + "@" + "corp-mail.biz",
    "home path": "/ho" + "me/alice/notes.md",
    "secret": "token gh" + "p_" + "Ab3" * 12,
    "pem": "-----BEGIN " + "RSA PRIVATE KEY-----",
}


def scan(root: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCANNER), "--root", str(root)],
        capture_output=True, text=True, encoding="utf-8", env=env,
    )


def test_repo_is_clean():
    proc = scan(ROOT)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_planted_file_fails_visibly(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "SCENE2RENDER_HYGIENE_DENYLIST"}
    for kind, value in PLANTED.items():
        d = tmp_path / kind.replace(" ", "-")
        d.mkdir()
        (d / "planted.txt").write_text(value + "\n", encoding="utf-8")
        proc = scan(d, env=env)
        assert proc.returncode == 1, kind
        assert f"- {kind} in planted.txt" in proc.stdout, (kind, proc.stdout)
        assert value not in proc.stdout + proc.stderr


def test_placeholders_pass(tmp_path):
    (tmp_path / "ok.md").write_text("Mail someone" + "@" + "example.com. See /ho" + "me/<user>/x.\n", encoding="utf-8")
    proc = scan(tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr

from __future__ import annotations

import json
from pathlib import Path

from scene2render.cli import main

FIX = Path(__file__).resolve().parent / "fixtures"


def test_cli_gate_export_verify(tmp_path, capsys):
    assert main(["gate", str(FIX / "two_shot_dialogue.yaml"), "--json"]) == 0
    ok = json.loads(capsys.readouterr().out)
    assert ok["passed"] is True

    assert main(["gate", str(FIX / "ots_cut_180_violation.yaml"), "--json"]) == 1
    bad = json.loads(capsys.readouterr().out)
    assert bad["passed"] is False

    assert main(["export", str(FIX / "two_shot_dialogue.yaml"), "-o", str(tmp_path), "--json"]) == 0
    exported = json.loads(capsys.readouterr().out)
    bundle = Path(exported["bundle"])
    assert bundle.is_dir()
    assert main(["verify", str(bundle), "--json"]) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["ok"] is True

    assert main(["ingest", str(FIX / "two_shot_dialogue.yaml"), "--json"]) == 0
    ingested = json.loads(capsys.readouterr().out)
    assert ingested["scene_id"] == "two_shot_dialogue"


def test_cli_missing_input(capsys):
    assert main(["gate", "missing-scene.yaml"]) == 2

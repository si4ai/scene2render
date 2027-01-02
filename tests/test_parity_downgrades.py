from __future__ import annotations

import json
from pathlib import Path

from scene2render.factory import build_pipeline

FIX = Path(__file__).resolve().parent / "fixtures"


def test_parity_records_downgrades(tmp_path):
    pipe = build_pipeline()
    scene = pipe.ingest(FIX / "two_shot_dialogue.yaml")
    report = pipe.gate(scene)
    bundle = pipe.export(scene, report, tmp_path)
    parity = json.loads((bundle / "parity_report.json").read_text(encoding="utf-8"))
    statuses = {e["capability"]: e["status"] for e in parity["entries"]}
    assert statuses["coordinate_authority"] == "exact"
    assert statuses["continuity_rules"] == "exact"
    assert statuses["disocclusion"] == "dropped"
    assert statuses["static_dynamic_caches"] == "dropped"
    for e in parity["entries"]:
        assert e["status"] in {"exact", "approximated", "dropped"}
        assert e["provenance"] in {"measured", "computed", "estimated", "downgraded"}
        assert 0.0 <= e["confidence"] <= 1.0
    assert parity["summary"]["dropped"] >= 2

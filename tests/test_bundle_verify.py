from __future__ import annotations

import json
from pathlib import Path

from scene2render.exporters.bundle import verify_bundle
from scene2render.factory import build_pipeline

FIX = Path(__file__).resolve().parent / "fixtures"


def export(name: str, out: Path, **opts):
    pipe = build_pipeline()
    scene = pipe.ingest(FIX / name)
    report = pipe.gate(scene)
    return pipe.export(scene, report, out, **opts)


def test_bundle_verifies_and_carries_license(tmp_path):
    bundle = export("two_shot_dialogue.yaml", tmp_path)
    result = verify_bundle(bundle)
    assert result["ok"], result
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["license"]["id"] == "CC-BY-4.0"
    assert manifest["license"]["attribution"] == "Example Studio"
    assert manifest["compute_device"] == "cpu"
    assert (bundle / "payload" / "contact_sheet.png").is_file()
    assert (bundle / "telemetry" / "gate_log.ndjson").is_file()


def test_tamper_fails_verify(tmp_path):
    bundle = export("two_shot_dialogue.yaml", tmp_path)
    target = bundle / "ir.scene.json"
    target.write_text(target.read_text(encoding="utf-8") + " ", encoding="utf-8")
    result = verify_bundle(bundle)
    assert not result["ok"]
    assert any("digest mismatch" in e for e in result["errors"])


def test_creator_key(tmp_path):
    key = tmp_path / "creator.key"
    key.write_bytes(b"creator-test-key-material")
    bundle = export("two_shot_dialogue.yaml", tmp_path / "out", signing_key=str(key))
    assert verify_bundle(bundle, str(key))["ok"]
    assert not verify_bundle(bundle)["ok"]


def test_clean_scene_is_not_quarantined_but_violation_is(tmp_path):
    clean = json.loads((export("two_shot_dialogue.yaml", tmp_path / "clean") / "manifest.json").read_text(encoding="utf-8"))
    bad = json.loads((export("ots_cut_180_violation.yaml", tmp_path / "bad") / "manifest.json").read_text(encoding="utf-8"))
    assert clean["quarantined"] is False
    assert bad["quarantined"] is True

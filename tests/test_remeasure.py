"""Zero-token A/B remeasure: identical bundles, pixel changes, regressions, verify, JSON."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from scene2render.cli import main
from scene2render.exporters.bundle import DEV_KEY, DEV_KEY_ID, sha256_file, sign_manifest
from scene2render.remeasure import remeasure

FIX = Path(__file__).resolve().parent / "fixtures"
READY = "two_shot_dialogue.default_pass.bundle"
QUAR = "ots_cut_180_violation.default_pass.bundle"


def export_suite(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for scene in sorted(FIX.glob("*.yaml")):
        assert main(["export", str(scene), "-o", str(out)]) == 0
    return out


def resign(bundle: Path) -> None:
    """Refresh digests and the dev signature after a deliberate edit."""
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"] = [
        {"path": p.relative_to(bundle).as_posix(), "sha256": sha256_file(p), "size_bytes": p.stat().st_size}
        for p in sorted(q for q in bundle.rglob("*") if q.is_file() and q.name != "manifest.json")
    ]
    manifest["signatures"] = [{"alg": "hmac-sha256", "key_id": DEV_KEY_ID, "value": sign_manifest(manifest, DEV_KEY)}]
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def edit_json(path: Path, fn) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    fn(doc)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(capsys, *args: str) -> tuple[int, str]:
    capsys.readouterr()
    code = main(["remeasure", *args])
    return code, capsys.readouterr().out


def test_identical_bundles(tmp_path, capsys):
    base = export_suite(tmp_path / "base")
    cand = tmp_path / "cand"
    shutil.copytree(base, cand)
    out = tmp_path / "diff"
    code, text = run(capsys, "--baseline", str(base), "--candidate", str(cand), "--out", str(out))
    assert code == 0
    assert "result: no regressions" in text
    assert "two_shot_dialogue" in text and "ots_cut_180_violation" in text
    assert not any(line.startswith("png ") for line in text.splitlines())
    assert list(out.glob("*.png")) == []
    result = remeasure(base, cand, out)
    assert result.ok
    assert all(f.png_changed == 0 for f in result.fixtures)
    assert all(p.hash_equal for f in result.fixtures for p in f.pngs)
    assert {p.kind for f in result.fixtures for p in f.pngs} == {"id", "depth", "normal", "overlay", "contact_sheet"}


def test_single_bundle_dirs(tmp_path):
    base = export_suite(tmp_path / "base")
    result = remeasure(base / READY, base / READY)
    assert result.ok and len(result.fixtures) == 1
    assert result.fixtures[0].fixture == "two_shot_dialogue"


def test_scene_fixture_dir_against_bundles(tmp_path):
    base = export_suite(tmp_path / "base")
    result = remeasure(FIX, base)
    assert result.ok
    assert sorted(f.fixture for f in result.fixtures) == ["ots_cut_180_violation", "two_shot_dialogue"]
    assert all(f.png_changed == 0 for f in result.fixtures)


def test_changed_png_pixels(tmp_path, capsys):
    base = export_suite(tmp_path / "base")
    cand = tmp_path / "cand"
    shutil.copytree(base, cand)
    target = cand / READY / "payload" / "two_shot.overlay.png"
    with Image.open(target) as im:
        arr = np.array(im.convert("RGB"))
    arr[10:20, 10:30] = (255, 0, 0)
    Image.fromarray(arr).save(target, format="PNG")
    resign(cand / READY)
    out = tmp_path / "diff"
    code, text = run(capsys, "--baseline", str(base), "--candidate", str(cand), "--out", str(out))
    assert code == 0  # pixel changes are reported, not failed
    written = sorted(p.name for p in out.glob("*.png"))
    assert written == ["two_shot_dialogue_two_shot.overlay_ab.png"]
    assert "two_shot.overlay.png" in text
    result = remeasure(base, cand, out)
    fixture = next(f for f in result.fixtures if f.fixture == "two_shot_dialogue")
    changed = [p for p in fixture.pngs if not p.pixels_equal]
    assert [p.file for p in changed] == ["two_shot.overlay.png"]
    assert changed[0].hash_equal is False
    assert changed[0].mae is not None and changed[0].mae > 0
    assert changed[0].max_abs_diff is not None and changed[0].max_abs_diff > 0
    with Image.open(out / written[0]) as ab:
        assert ab.width > arr.shape[1] * 2
    other = next(f for f in result.fixtures if f.fixture == "ots_cut_180_violation")
    assert other.png_changed == 0


def test_gate_regression_ready_to_quarantined(tmp_path, capsys):
    base = export_suite(tmp_path / "base")
    cand = tmp_path / "cand"
    shutil.copytree(base, cand)
    bundle = cand / READY

    def quarantine(doc):
        doc["quarantined"] = True
        doc["stat_block"]["gate_errors"] = 1

    edit_json(bundle / "manifest.json", quarantine)
    (bundle / "telemetry" / "gate_log.ndjson").write_text(
        json.dumps({"gate": "axis_180", "shot": "ots_a", "code": "axis_crossed", "severity": "error", "message": "synthetic"}, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    resign(bundle)
    code, text = run(capsys, "--baseline", str(base), "--candidate", str(cand))
    assert code == 1
    assert "regressed ready->quarantined" in text
    assert "+error:axis_180:axis_crossed" in text
    assert "regression two_shot_dialogue: gate ready -> quarantined" in text
    result = remeasure(base, cand)
    fixture = next(f for f in result.fixtures if f.fixture == "two_shot_dialogue")
    assert fixture.gate is not None and fixture.gate.change == "regressed"
    assert fixture.verify is not None and fixture.verify.candidate_ok


def test_gate_improvement_is_not_a_regression(tmp_path):
    base = export_suite(tmp_path / "base")
    cand = tmp_path / "cand"
    shutil.copytree(base, cand)
    bundle = base / READY

    def quarantine(doc):
        doc["quarantined"] = True
        doc["stat_block"]["gate_errors"] = 1

    edit_json(bundle / "manifest.json", quarantine)
    resign(bundle)
    result = remeasure(base, cand)
    assert result.ok
    fixture = next(f for f in result.fixtures if f.fixture == "two_shot_dialogue")
    assert fixture.gate is not None
    assert fixture.gate.change == "improved"
    assert (fixture.gate.baseline, fixture.gate.candidate) == ("quarantined", "ready")


def test_parity_downgrade_regression(tmp_path, capsys):
    base = export_suite(tmp_path / "base")
    cand = tmp_path / "cand"
    shutil.copytree(base, cand)
    bundle = cand / READY

    def drop(doc):
        for entry in doc["entries"]:
            if entry["capability"] == "instance_identity":
                entry["status"] = "dropped"
        doc["summary"] = {s: sum(1 for e in doc["entries"] if e["status"] == s) for s in ("exact", "approximated", "dropped")}

    edit_json(bundle / "parity_report.json", drop)
    resign(bundle)
    code, text = run(capsys, "--baseline", str(base), "--candidate", str(cand))
    assert code == 1
    assert "instance_identity approximated -> dropped (regressed)" in text
    result = remeasure(base, cand)
    fixture = next(f for f in result.fixtures if f.fixture == "two_shot_dialogue")
    assert fixture.parity is not None
    assert fixture.parity.change == "regressed"
    assert fixture.parity.delta["dropped"] == 1
    assert fixture.verify is not None and fixture.verify.candidate_ok


def test_verify_failure_detected(tmp_path, capsys):
    base = export_suite(tmp_path / "base")
    cand = tmp_path / "cand"
    shutil.copytree(base, cand)
    target = cand / READY / "payload" / "contact_sheet.png"
    target.write_bytes(target.read_bytes() + b"\x00")
    code, text = run(capsys, "--baseline", str(base), "--candidate", str(cand))
    assert code == 1
    assert "ok/fail" in text
    assert "candidate bundle fails verify" in text


def test_missing_candidate_fixture_is_a_regression(tmp_path):
    base = export_suite(tmp_path / "base")
    cand = tmp_path / "cand"
    shutil.copytree(base, cand)
    shutil.rmtree(cand / QUAR)
    result = remeasure(base, cand)
    assert not result.ok
    assert any("missing from candidate" in r for r in result.regressions)


def test_timing_noise_is_not_a_regression(tmp_path):
    base = export_suite(tmp_path / "base")
    cand = tmp_path / "cand"
    shutil.copytree(base, cand)
    bundle = cand / READY

    def slow(doc):
        doc["stat_block"]["raster_ms"] = 9999.0
        doc["stat_block"]["export_ms"] = 9999.0

    edit_json(bundle / "manifest.json", slow)
    resign(bundle)
    result = remeasure(base, cand)
    assert result.ok
    fixture = next(f for f in result.fixtures if f.fixture == "two_shot_dialogue")
    assert fixture.timing is not None and fixture.timing.raster_ms_delta > 9000


def test_json_output(tmp_path, capsys):
    base = export_suite(tmp_path / "base")
    code, text = run(capsys, "--baseline", str(base), "--candidate", str(base), "--json")
    assert code == 0
    doc = json.loads(text)
    assert doc["ok"] is True
    assert doc["regressions"] == []
    assert doc["side_by_side"] == []
    assert len(doc["fixtures"]) == 2
    for fixture in doc["fixtures"]:
        assert fixture["gate"]["change"] == "unchanged"
        assert fixture["parity"]["change"] == "unchanged"
        assert fixture["verify"]["baseline_ok"] and fixture["verify"]["candidate_ok"]
        assert len(fixture["manifest_bytes"]) == 2


def test_bad_input_exits_2(tmp_path, capsys):
    assert main(["remeasure", "--baseline", str(tmp_path / "nope"), "--candidate", str(tmp_path)]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["remeasure", "--baseline", str(empty), "--candidate", str(empty)]) == 2

"""Tests for the deterministic post-render frame auditor and the audit command."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from scene2render.cli import main
from scene2render.factory import build_auditor, build_pipeline
from scene2render.interfaces import PostAuditor
from scene2render.runtime.post_audit import AuditReport, DeterministicFrameAuditor, FrameAuditor

FIX = Path(__file__).resolve().parent / "fixtures"
SHOTS = ("two_shot", "ots_a")


def export_vt(out: Path) -> Path:
    pipe = build_pipeline(target="video_tensors")
    scene = pipe.ingest(FIX / "two_shot_dialogue.yaml")
    return pipe.export(scene, pipe.gate(scene), out)


def frames_copy(bundle: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for s in SHOTS:
        shutil.copy(bundle / "renders" / f"{s}_id.png", dest / f"{s}_id.png")
    return dest


def codes(report: AuditReport) -> set[str]:
    return {f.code for f in report.findings}


def test_auditor_contracts():
    auditor = build_auditor()
    assert isinstance(auditor, DeterministicFrameAuditor)
    assert isinstance(auditor, FrameAuditor)
    assert isinstance(auditor, PostAuditor)


def test_self_audit_passes(tmp_path):
    bundle = export_vt(tmp_path)
    report = build_auditor().audit_frames(bundle, bundle / "renders")
    assert report.passed, report.to_dict()
    assert report.findings == []
    assert report.shots == list(SHOTS)
    assert build_auditor().audit(bundle, bundle / "renders")["passed"] is True


def test_cli_self_audit_json_exit_0(tmp_path, capsys):
    bundle = export_vt(tmp_path)
    assert main(["audit", "--bundle", str(bundle), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is True
    assert out["frames"] == "renders"


def test_horizontal_flip_is_caught(tmp_path, capsys):
    bundle = export_vt(tmp_path)
    frames = frames_copy(bundle, tmp_path / "flip")
    for s in SHOTS:
        p = frames / f"{s}_id.png"
        ImageOps.mirror(Image.open(p)).save(p)
    report = build_auditor().audit_frames(bundle, frames)
    assert not report.passed
    assert "polarity_flip" in codes(report)
    assert main(["audit", "--bundle", str(bundle), "--frames", str(frames), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["passed"] is False


def test_blank_frame_is_caught(tmp_path):
    bundle = export_vt(tmp_path)
    frames = frames_copy(bundle, tmp_path / "blank")
    Image.new("RGB", (320, 180), (18, 18, 22)).save(frames / "two_shot_id.png")
    report = build_auditor().audit_frames(bundle, frames)
    assert not report.passed
    bad = [f for f in report.findings if f.code == "silhouette_iou"]
    assert bad and bad[0].shot_id == "two_shot" and bad[0].metric == 0.0


def test_occluded_frame_is_caught(tmp_path):
    bundle = export_vt(tmp_path)
    frames = frames_copy(bundle, tmp_path / "occ")
    p = frames / "two_shot_id.png"
    im = Image.open(p).convert("RGB")
    ImageDraw.Draw(im).rectangle([0, 0, 160, 180], fill=(18, 18, 22))
    im.save(p)
    report = build_auditor().audit_frames(bundle, frames)
    assert not report.passed
    assert "silhouette_iou" in codes(report)


def test_drifted_frame_is_caught(tmp_path):
    bundle = export_vt(tmp_path)
    frames = frames_copy(bundle, tmp_path / "drift")
    p = frames / "ots_a_id.png"
    im = Image.open(p).convert("RGB")
    shifted = Image.new("RGB", im.size, (18, 18, 22))
    shifted.paste(im, (0, 40))
    shifted.save(p)
    report = build_auditor().audit_frames(bundle, frames)
    assert not report.passed
    assert codes(report) & {"framing_drift", "silhouette_iou"}


def test_missing_frame_is_caught(tmp_path):
    bundle = export_vt(tmp_path)
    frames = frames_copy(bundle, tmp_path / "missing")
    (frames / "ots_a_id.png").unlink()
    report = build_auditor().audit_frames(bundle, frames)
    assert not report.passed
    assert "frame_missing" in codes(report)


def test_cut_seam_screen_side_jump_is_caught(tmp_path):
    bundle = export_vt(tmp_path)
    frames = frames_copy(bundle, tmp_path / "seam")
    p = frames / "ots_a_id.png"
    ImageOps.mirror(Image.open(p)).save(p)
    report = build_auditor().audit_frames(bundle, frames)
    assert not report.passed
    seam = [f for f in report.findings if f.code == "cut_seam_flip"]
    assert seam and seam[0].shot_id == "two_shot->ots_a"


def test_findings_are_typed(tmp_path):
    bundle = export_vt(tmp_path)
    frames = frames_copy(bundle, tmp_path / "blank")
    Image.new("RGB", (320, 180), (18, 18, 22)).save(frames / "ots_a_id.png")
    doc = build_auditor().audit(bundle, frames)
    for f in doc["findings"]:
        assert set(f) == {"code", "severity", "shot_id", "metric", "threshold", "detail"}
    assert "errors" in doc["summary"]


def test_audit_missing_bundle_is_error(tmp_path, capsys):
    assert main(["audit", "--bundle", str(tmp_path / "nope")]) == 2


def test_audit_writes_telemetry(tmp_path, monkeypatch):
    bundle = export_vt(tmp_path)
    log = tmp_path / "tel.jsonl"
    monkeypatch.setenv("AED_TELEMETRY_PATH", str(log))
    assert main(["audit", "--bundle", str(bundle), "--json"]) == 0
    frames = frames_copy(bundle, tmp_path / "blank")
    Image.new("RGB", (320, 180), (18, 18, 22)).save(frames / "two_shot_id.png")
    assert main(["audit", "--bundle", str(bundle), "--frames", str(frames)]) == 1
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [e["cmd"] for e in events] == ["scene2render audit", "scene2render audit"]
    assert [e["exit_code"] for e in events] == [0, 1]

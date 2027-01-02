"""contract tests for the video_tensors target exporter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scene2render.cli import main
from scene2render.exporters.bundle import sha256_file, verify_bundle
from scene2render.exporters.video_tensors import VideoTensorsExporter
from scene2render.factory import build_pipeline
from scene2render.interfaces import TargetExporter

FIX = Path(__file__).resolve().parent / "fixtures"


def export_vt(out: Path, name: str = "two_shot_dialogue.yaml", **opts) -> Path:
    pipe = build_pipeline(target="video_tensors")
    scene = pipe.ingest(FIX / name)
    report = pipe.gate(scene)
    return pipe.export(scene, report, out, **opts)


def test_exporter_is_target_exporter():
    assert issubclass(VideoTensorsExporter, TargetExporter)
    assert VideoTensorsExporter().capabilities()["depth_map"] == "exact"


def test_bundle_layout_and_offline_verify(tmp_path):
    bundle = export_vt(tmp_path)
    assert bundle.name == "two_shot_dialogue.video_tensors.bundle"
    for rel in (
        "manifest.json",
        "ir.scene.json",
        "parity_report.json",
        "tensors/control_pack.npz",
        "tensors/tensor_manifest.json",
        "renders/two_shot_depth.png",
        "renders/two_shot_normal.png",
        "renders/two_shot_id.png",
        "renders/two_shot_contact_sheet.png",
        "renders/ots_a_contact_sheet.png",
    ):
        assert (bundle / rel).is_file(), rel
    result = verify_bundle(bundle)
    assert result["ok"], result
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["target"] == "video_tensors"
    assert manifest["license"]["id"] == "CC-BY-4.0"
    assert manifest["quarantined"] is False
    listed = {f["path"] for f in manifest["files"]}
    assert "tensors/control_pack.npz" in listed and "renders/two_shot_id.png" in listed


def test_tampered_tensor_fails_verify(tmp_path):
    bundle = export_vt(tmp_path)
    p = bundle / "tensors" / "control_pack.npz"
    p.write_bytes(p.read_bytes() + b"\0")
    assert not verify_bundle(bundle)["ok"]


def test_control_pack_shapes_dtypes_ranges(tmp_path):
    bundle = export_vt(tmp_path)
    meta = json.loads((bundle / "tensors" / "tensor_manifest.json").read_text(encoding="utf-8"))
    assert meta["shot_order"] == ["two_shot", "ots_a"]
    assert meta["frame_rate"] == 24
    with np.load(bundle / "tensors" / "control_pack.npz") as pack:
        for shot in meta["shot_order"]:
            depth = pack[f"{shot}/depth"]
            normal = pack[f"{shot}/normal"]
            ids = pack[f"{shot}/id_mask"]
            cam = pack[f"{shot}/camera_matrix"]
            gaze = pack[f"{shot}/gaze_rays"]
            assert depth.shape == (180, 320) and depth.dtype == np.float32
            assert depth.min() >= 0.0 and depth.max() <= 1.0 and depth.max() > 0.9
            assert normal.shape == (180, 320, 3) and normal.dtype == np.float32
            assert normal.min() >= -1.0 and normal.max() <= 1.0
            hit = ids > 0
            lengths = np.linalg.norm(normal[hit], axis=-1)
            assert np.allclose(lengths, 1.0, atol=1e-5)
            assert ids.shape == (180, 320) and ids.dtype == np.uint8
            assert set(np.unique(ids)) <= {0, 1, 2} and hit.any()
            assert cam.shape == (4, 4) and cam.dtype == np.float32
            assert np.allclose(cam[3], [0, 0, 0, 1])
            assert gaze.shape == (2, 6) and gaze.dtype == np.float32
    shot = meta["shots"][0]
    assert set(shot["visible_face_side"]) == {"actor_a", "actor_b"}


def test_export_is_deterministic(tmp_path):
    a = export_vt(tmp_path / "a")
    b = export_vt(tmp_path / "b")
    for rel in ("tensors/control_pack.npz", "tensors/tensor_manifest.json", "renders/two_shot_id.png", "ir.scene.json"):
        assert sha256_file(a / rel) == sha256_file(b / rel), rel


def test_parity_receipts_are_honest(tmp_path):
    bundle = export_vt(tmp_path)
    parity = json.loads((bundle / "parity_report.json").read_text(encoding="utf-8"))
    assert parity["target"] == "video_tensors"
    status = {e["capability"]: e["status"] for e in parity["entries"]}
    for cap in ("depth_map", "surface_normals", "id_silhouette_mask", "camera_extrinsics"):
        assert status[cap] == "exact"
    assert status["rig_skeleton_skinning"] == "dropped"
    assert status["interactive_timeline_slots"] == "dropped"
    for e in parity["entries"]:
        assert e["status"] in {"exact", "approximated", "dropped"}
        assert e["provenance"] in {"measured", "computed", "estimated", "downgraded"}
        assert 0.0 <= e["confidence"] <= 1.0
        assert e["note"]
    assert parity["summary"]["dropped"] == 2


def test_cli_target_video_tensors_json(tmp_path, capsys):
    assert main(["export", str(FIX / "two_shot_dialogue.yaml"), "--target", "video_tensors", "-o", str(tmp_path), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    bundle = Path(out["bundle"])
    assert bundle.name.endswith(".video_tensors.bundle")
    assert out["quarantined"] is False
    assert main(["verify", str(bundle), "--json"]) == 0


def test_cli_default_target_is_animatronic(tmp_path, capsys):
    assert main(["export", str(FIX / "two_shot_dialogue.yaml"), "-o", str(tmp_path), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert Path(out["bundle"]).name == "two_shot_dialogue.default_pass.bundle"
    assert main(["export", str(FIX / "two_shot_dialogue.yaml"), "--target", "animatronic", "-o", str(tmp_path / "b"), "--json"]) == 0
    assert Path(json.loads(capsys.readouterr().out)["bundle"]).name == "two_shot_dialogue.default_pass.bundle"


def test_cli_unknown_target_is_usage_error(tmp_path):
    import pytest

    with pytest.raises(SystemExit) as exc:
        main(["export", str(FIX / "two_shot_dialogue.yaml"), "--target", "nope", "-o", str(tmp_path)])
    assert exc.value.code == 2

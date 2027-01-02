"""milestone 3: motion, disocclusion, optics, docker, and render settings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scene2render.cli import main
from scene2render.factory import build_pipeline
from scene2render.gates.motion import MotionContinuityGate
from scene2render.render_settings import resolve_render, size_for_aspect
from scene2render.solvers.disocclusion import DepthIdDisocclusionSolver
from scene2render.solvers.motion import DeterministicMotionSolver
from scene2render.solvers.optics import compute_coc_map

ROOT = Path(__file__).resolve().parent.parent
FIX = Path(__file__).resolve().parent / "fixtures"
DOLLY = ROOT / "fixtures" / "dolly_reveal_optics.yaml"


def _scene(path: Path):
    return build_pipeline().ingest(path)


def test_keyframe_interpolation_hits_ends_and_eases():
    scene = _scene(DOLLY)
    shot = scene.shots[0]
    samples = DeterministicMotionSolver().sample_shot_frames(scene, shot)
    assert [s.frame for s in samples] == list(range(0, 24))
    assert samples[0].camera_pos == pytest.approx((0.0, 1.25, 5.2))
    assert samples[-1].camera_pos == pytest.approx((2.6, 1.25, 4.6))
    mid = samples[12]
    linear_x = 0.0 + (2.6 - 0.0) * (12 / 23)
    assert mid.camera_pos[0] != pytest.approx(linear_x, abs=1e-6)
    assert samples[0].focus_distance == pytest.approx(3.6)
    assert samples[-1].focus_distance == pytest.approx(4.8)
    again = DeterministicMotionSolver().sample_shot_frames(scene, shot)
    assert [s.to_dict() for s in samples] == [s.to_dict() for s in again]


def test_static_scene_has_one_sample_and_no_motion_findings():
    scene = _scene(FIX / "two_shot_dialogue.yaml")
    shot = scene.shots[0]
    assert not shot.has_motion
    samples = DeterministicMotionSolver().sample_shot_frames(scene, shot)
    assert len(samples) == 1
    assert MotionContinuityGate().check(scene) == []


def test_clean_dolly_passes_motion_gate():
    scene = _scene(DOLLY)
    report = build_pipeline().gate(scene)
    assert report.passed
    assert not any(f.gate == "motion_continuity" for f in report.findings)


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "scene.yaml"
    path.write_text(text, encoding="utf-8")
    return path


BASE = """
schema_version: "0.1"
scene_id: motion_case
actors:
  - id: actor_a
    position: [-0.7, 0.0, 0.0]
    height: 1.7
    radius: 0.22
  - id: actor_b
    position: [0.7, 0.0, 0.0]
    height: 1.7
    radius: 0.22
axis:
  subjects: [actor_a, actor_b]
shots:
  - id: move
    camera:
      position: [0.0, 1.5, 4.0]
      look_at: [0.0, 1.2, 0.0]
      fov_y_deg: 40
    subjects: [actor_a, actor_b]
    duration_s: 1.0
    keyframes:
{keys}
"""


def test_teleport_fails_motion_gate(tmp_path):
    keys = """
      - frame: 0
        camera_pos: [0.0, 1.5, 4.0]
        look_at: [0.0, 1.2, 0.0]
      - frame: 1
        camera_pos: [6.0, 1.5, 4.0]
        look_at: [0.0, 1.2, 0.0]
      - frame: 12
        camera_pos: [6.4, 1.5, 4.0]
        look_at: [0.0, 1.2, 0.0]
"""
    scene = _scene(_write(tmp_path, BASE.format(keys=keys)))
    findings = MotionContinuityGate().check(scene)
    assert any(f.code == "camera_teleport" for f in findings)


def test_mid_shot_axis_crossing_fails(tmp_path):
    keys = """
      - frame: 0
        camera_pos: [0.0, 1.5, 4.0]
        look_at: [0.0, 1.2, 0.0]
      - frame: 23
        camera_pos: [0.0, 1.5, -4.0]
        look_at: [0.0, 1.2, 0.0]
"""
    scene = _scene(_write(tmp_path, BASE.format(keys=keys)))
    findings = MotionContinuityGate().check(scene)
    assert any(f.code == "mid_shot_axis_crossed" for f in findings)


def test_disocclusion_mask_non_empty_on_dolly():
    scene = _scene(DOLLY)
    shot = scene.shots[0]
    solved = DepthIdDisocclusionSolver().solve_shot(scene, shot)
    mask = solved["disocclusion_mask"]
    assert mask.dtype == np.uint8
    assert solved["occlusion_mask"].dtype == np.uint8
    assert int((mask > 0).sum()) > 0
    assert solved["stats"]["disoccluded_pixels"] > 0


def test_thin_lens_coc_math():
    depth = np.array([[2.0, 4.0, 6.0, 8.0]], dtype=np.float64)
    coc = compute_coc_map(depth, 50.0, 2.8, 4.0, 36.0)
    assert coc.dtype == np.float32
    assert coc[0, 1] == pytest.approx(0.0, abs=1e-6)
    assert coc[0, 0] > coc[0, 1]
    assert coc[0, 3] > coc[0, 2] > coc[0, 1]
    wide = compute_coc_map(depth, 50.0, 1.4, 4.0, 36.0)
    narrow = compute_coc_map(depth, 50.0, 8.0, 4.0, 36.0)
    assert wide[0, 0] > coc[0, 0] > narrow[0, 0]
    assert wide[0, 3] > narrow[0, 3]


def test_video_tensors_motion_outputs(tmp_path):
    pipe = build_pipeline(target="video_tensors")
    scene = pipe.ingest(DOLLY)
    report = pipe.gate(scene)
    bundle = pipe.export(scene, report, tmp_path)
    pack = np.load(bundle / "tensors" / "control_pack.npz")
    assert pack["dolly_reveal/disocclusion_mask"].dtype == np.uint8
    assert pack["dolly_reveal/coc_map"].dtype == np.float32
    assert int((pack["dolly_reveal/disocclusion_mask"] > 0).sum()) > 0
    assert (bundle / "renders" / "dolly_reveal_disocclusion.png").is_file()
    manifest = json.loads((bundle / "tensors" / "tensor_manifest.json").read_text(encoding="utf-8"))
    assert manifest["resolution"] == {"width": 320, "height": 180}
    assert manifest["fps"] == 24
    parity = json.loads((bundle / "parity_report.json").read_text(encoding="utf-8"))
    status = {e["capability"]: e["status"] for e in parity["entries"]}
    assert status["lens_optics"] == "exact"
    assert status["disocclusion"] == "exact"
    assert json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))["quarantined"] is False


def test_blender_optics_dof_export(tmp_path):
    pipe = build_pipeline(target="blender_bpy")
    scene = pipe.ingest(DOLLY)
    report = pipe.gate(scene)
    bundle = pipe.export(scene, report, tmp_path)
    payload = json.loads((bundle / "blender" / "scene_payload.json").read_text(encoding="utf-8"))
    dof = payload["shots"][0]["camera"]["dof"]
    assert dof["use_dof"] is True
    assert dof["focus_distance"] == pytest.approx(3.6)
    assert dof["aperture_fstop"] == pytest.approx(2.8)
    script = (bundle / "blender" / "render_scene.py").read_text(encoding="utf-8")
    assert "dof.use_dof" in script
    assert "focus_distance" in script
    assert "aperture_fstop" in script
    parity = json.loads((bundle / "parity_report.json").read_text(encoding="utf-8"))
    status = {e["capability"]: e["status"] for e in parity["entries"]}
    assert status["lens_optics"] == "exact"


def test_existing_video_tensors_keys_unchanged(tmp_path):
    pipe = build_pipeline(target="video_tensors")
    scene = pipe.ingest(FIX / "two_shot_dialogue.yaml")
    bundle = pipe.export(scene, pipe.gate(scene), tmp_path)
    pack = np.load(bundle / "tensors" / "control_pack.npz")
    assert sorted(pack.files) == [
        "ots_a/camera_matrix",
        "ots_a/depth",
        "ots_a/gaze_rays",
        "ots_a/id_mask",
        "ots_a/normal",
        "two_shot/camera_matrix",
        "two_shot/depth",
        "two_shot/gaze_rays",
        "two_shot/id_mask",
        "two_shot/normal",
    ]
    assert pack["two_shot/depth"].shape == (180, 320)


def test_docker_files_present():
    cpu = (ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    gpu = (ROOT / "docker" / "Dockerfile.gpu").read_text(encoding="utf-8")
    compose = (ROOT / "docker" / "compose.gpu.yml").read_text(encoding="utf-8")
    assert "python:3.12-slim" in cpu
    assert "scene2render" in cpu
    assert "nvidia/cuda" in gpu
    assert "blender" in gpu.lower()
    assert "gpus:" in compose


@pytest.mark.parametrize(
    "aspect,expected",
    [
        ("16:9", (320, 180)),
        ("5:2", (320, 128)),
        ("9:16", (180, 320)),
        ("4:3", (320, 240)),
        ("1:1", (320, 320)),
        ("2.39:1", (320, 134)),
        ("21:9", (320, 137)),
    ],
)
def test_aspect_presets(aspect, expected):
    settings = resolve_render({"aspect": aspect})
    assert (settings.width, settings.height) == expected
    assert size_for_aspect(settings.aspect) == expected or aspect in {"16:9"}


def test_exact_size_overrides_aspect():
    settings = resolve_render({"aspect": "16:9", "size": "1280x512"})
    assert (settings.width, settings.height) == (1280, 512)


def _png_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


@pytest.mark.parametrize("fps", [30, 60])
def test_cli_fps(tmp_path, fps):
    out = tmp_path / "out"
    rc = main(["export", str(FIX / "two_shot_dialogue.yaml"), "--target", "video_tensors", "--fps", str(fps), "-o", str(out)])
    assert rc == 0
    bundle = next(out.glob("*.bundle"))
    manifest = json.loads((bundle / "tensors" / "tensor_manifest.json").read_text(encoding="utf-8"))
    assert manifest["fps"] == fps
    assert manifest["frame_rate"] == fps
    ir = json.loads((bundle / "ir.scene.json").read_text(encoding="utf-8"))
    assert ir["render"]["fps"] == fps


@pytest.mark.parametrize(
    "aspect,expected",
    [("5:2", (320, 128)), ("16:9", (320, 180)), ("9:16", (180, 320)), ("2.39:1", (320, 134))],
)
def test_cli_aspect_presets(tmp_path, aspect, expected):
    out = tmp_path / "out"
    rc = main([
        "export", str(FIX / "two_shot_dialogue.yaml"),
        "--target", "video_tensors", "--aspect", aspect, "-o", str(out),
    ])
    assert rc == 0
    bundle = next(out.glob("*.bundle"))
    pack = np.load(bundle / "tensors" / "control_pack.npz")
    assert pack["two_shot/depth"].shape == (expected[1], expected[0])
    assert _png_size(bundle / "renders" / "two_shot_id.png") == expected


@pytest.mark.parametrize("size", ["320x180", "1920x1080", "1280x512"])
def test_cli_exact_size(tmp_path, size):
    w, h = (int(x) for x in size.split("x"))
    out = tmp_path / "out"
    rc = main([
        "export", str(FIX / "two_shot_dialogue.yaml"),
        "--target", "animatronic", "--size", size, "-o", str(out),
    ])
    assert rc == 0
    bundle = next(out.glob("*.bundle"))
    assert _png_size(bundle / "payload" / "two_shot.id.png") == (w, h)


def test_scene_render_block_and_cli_override(tmp_path):
    scene_path = tmp_path / "sized.yaml"
    scene_path.write_text(
        (FIX / "two_shot_dialogue.yaml").read_text(encoding="utf-8")
        + "\nrender:\n  fps: 30\n  aspect: \"5:2\"\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    assert main(["export", str(scene_path), "--target", "video_tensors", "-o", str(out)]) == 0
    bundle = next(out.glob("*.bundle"))
    manifest = json.loads((bundle / "tensors" / "tensor_manifest.json").read_text(encoding="utf-8"))
    assert manifest["resolution"] == {"width": 320, "height": 128}
    assert manifest["fps"] == 30

    out2 = tmp_path / "out2"
    assert main([
        "export", str(scene_path), "--target", "blender_bpy",
        "--size", "1280x512", "--fps", "60", "-o", str(out2),
    ]) == 0
    bundle2 = next(out2.glob("*.bundle"))
    payload = json.loads((bundle2 / "blender" / "scene_payload.json").read_text(encoding="utf-8"))
    assert payload["render"]["resolution"] == {"width": 1280, "height": 512}
    assert payload["render"]["fps"] == 60
    assert payload["shots"][0]["camera"]["resolution"] == {"width": 1280, "height": 512}
    assert "scene.render.fps" in (bundle2 / "blender" / "render_scene.py").read_text(encoding="utf-8")


def test_fusion_uses_configured_size_and_fps(tmp_path):
    out = tmp_path / "out"
    rc = main([
        "export", str(FIX / "two_shot_dialogue.yaml"),
        "--target", "resolve_fusion", "--aspect", "9:16", "--fps", "30", "-o", str(out),
    ])
    assert rc == 0
    bundle = next(out.glob("*.bundle"))
    manifest = json.loads((bundle / "fusion" / "fusion_manifest.json").read_text(encoding="utf-8"))
    assert manifest["resolution"] == {"width": 180, "height": 320}
    assert manifest["frame_rate"] == 30
    comp = (bundle / "fusion" / "two_shot.comp").read_text(encoding="utf-8")
    assert "frame_rate = 30" in comp
    assert "Width" in comp
    # 2.0 s at 30 fps is 60 frames, range 0..59
    assert "RenderRange = { 0, 59 }" in comp
    assert _png_size(bundle / "renders" / "two_shot_id.png") == (180, 320)


def test_audit_accepts_non_16_9_and_flags_aspect_mismatch(tmp_path):
    out = tmp_path / "out"
    assert main([
        "export", str(FIX / "two_shot_dialogue.yaml"),
        "--target", "video_tensors", "--aspect", "5:2", "-o", str(out),
    ]) == 0
    bundle = next(out.glob("*.bundle"))
    assert main(["audit", "--bundle", str(bundle), "--json"]) == 0

    frames = tmp_path / "frames"
    frames.mkdir()
    for shot in ("two_shot", "ots_a"):
        src = bundle / "renders" / f"{shot}_id.png"
        with Image.open(src) as im:
            im.resize((180, 320), Image.NEAREST).save(frames / f"{shot}_id.png")
    rc = main(["audit", "--bundle", str(bundle), "--frames", str(frames), "--json"])
    assert rc == 1

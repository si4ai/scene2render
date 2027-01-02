"""Regression tests for the blocking defects reported on the 0.1.0 fold."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scene2render.cli import main
from scene2render.emitters.default_pass import DefaultPassEmitter
from scene2render.emitters.mannequin_3d import resolve_frame_state
from scene2render.errors import Scene2RenderError
from scene2render.exporters.bundle import verify_bundle
from scene2render.exporters.editorial import write_editorial_handoffs
from scene2render.factory import build_pipeline
from scene2render.render_settings import apply_cli_overrides

UNSAFE_IDS = [
    "../escape",
    "a/b",
    "..\\win",
    "/absolute",
    "\\\\server\\share",
    "C:\\absolute",
    "C:relative",
    "a..b",
    "..",
    ".",
    "",
    "space id",
    "newline\n",
    "nul\u0000id",
    "CON",
    "trail."
]


def raw_scene() -> dict:
    return {
        "scene_id": "regression",
        "render": {"fps": 24, "size": "160x96"},
        "actors": [{"id": "actor", "position": [0, 0, 0]}],
        "props": [{"id": "cup", "position": [0.3, 0.5, 0]}],
        "shots": [
            {
                "id": "wide",
                "duration_s": 1.0,
                "subjects": ["actor"],
                "camera": {"position": [0, 1, 5], "look_at": [0, 1, 0]},
            }
        ],
    }


def write_scene(tmp_path: Path, raw: dict, name: str = "scene.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def has_subtitle(path: Path) -> bool:
    # The burned-in subtitle bar has a gold outline and speaker dot.
    rgb = np.asarray(Image.open(path).convert("RGB"))
    bottom = rgb[rgb.shape[0] // 2 :]
    return bool(np.any(np.all(bottom == (250, 184, 42), axis=-1)))


def video_frame_count(path: Path) -> int:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames,r_frame_rate", "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    return int(json.loads(result.stdout)["streams"][0]["nb_read_frames"])


def test_full_three_second_shot_renders_every_frame(tmp_path):
    raw = raw_scene()
    shot = raw["shots"][0]
    shot["duration_s"] = 3.0
    shot["dialogue"] = [
        {"speaker": "actor", "text": "The final line.", "start_s": 2.7, "end_s": 2.9}
    ]
    source = write_scene(tmp_path, raw)
    args = ["export", str(source), "-o", str(tmp_path / "out")]
    has_video = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
    if has_video:
        args += ["--video", "mp4"]
    assert main(args) == 0

    bundle = tmp_path / "out" / "regression.default_pass.bundle"
    payload = bundle / "payload"
    frames = sorted((payload / "frames").glob("wide_f*.png"))
    assert [p.name for p in frames] == [f"wide_f{i:04d}.png" for i in range(72)]
    assert not has_subtitle(frames[64])
    assert has_subtitle(frames[65])
    assert has_subtitle(frames[70])  # 2.9 s at 24 fps rounds to frame 70, inclusive
    assert not has_subtitle(frames[71])
    assert verify_bundle(bundle)["ok"]
    if has_video:
        assert video_frame_count(payload / "animatic.mp4") == 72


def test_motion_samples_follow_nonzero_keyframe_numbers(tmp_path):
    raw = raw_scene()
    raw["shots"][0]["keyframes"] = [
        {
            "frame": 10, "camera_pos": [0, 1, 5], "look_at": [0, 1, 0],
            "subject_offsets": {"actor": [0, 0, 0]},
        },
        {
            "frame": 20, "camera_pos": [2, 1, 5], "look_at": [0, 1, 0],
            "subject_offsets": {"actor": [1, 0, 0]},
        },
    ]
    scene = build_pipeline().ingest(write_scene(tmp_path, raw))
    shot = scene.shots[0]
    expected = {
        0: (0.0, 0.0),
        9: (0.0, 0.0),
        10: (0.0, 0.0),
        15: (1.0, 0.5),
        20: (2.0, 1.0),
        23: (2.0, 1.0),
    }
    for frame, (camera_x, actor_x) in expected.items():
        state = resolve_frame_state(scene, shot, frame)
        assert state.frame == frame
        assert state.shot.camera.position == pytest.approx((camera_x, 1.0, 5.0))
        assert state.actor_pos["actor"][0] == pytest.approx(actor_x)

    emitter = DefaultPassEmitter()
    for frame in (10, 20):
        rendered = emitter.render_shot(scene, shot, frame_idx=frame)
        sample_camera = 0.0 if frame == 10 else 2.0
        static = raw_scene()
        static["shots"][0]["camera"]["position"] = [sample_camera, 1, 5]
        static["actors"][0]["position"] = [0.0 if frame == 10 else 1.0, 0, 0]
        reference = build_pipeline().ingest(write_scene(tmp_path, static, "reference.json"))
        ref_passes = emitter.render_shot(reference, reference.shots[0])
        assert np.array_equal(np.asarray(rendered["depth"]), np.asarray(ref_passes["depth"]))


@pytest.mark.parametrize("fps", [30, 60])
def test_dialogue_seconds_use_cli_fps_in_frames_and_srt(tmp_path, fps):
    raw = raw_scene()
    raw["shots"][0]["duration_s"] = 0.5
    raw["shots"][0]["dialogue"] = [
        {"speaker": "actor", "text": "Shot dialogue.", "start_s": 0.1, "end_s": 0.2}
    ]
    raw["dialogue"] = [
        {"speaker": "actor", "text": "Scene dialogue.", "start_s": 0.3, "end_s": 0.4},
    ]
    raw["shots"][0]["dialogue"].insert(
        0, {"speaker": "actor", "text": "Frame dialogue.", "start_frame": 0, "end_frame": 0}
    )
    source = write_scene(tmp_path, raw)
    assert main(["export", str(source), "-o", str(tmp_path / "out"), "--fps", str(fps)]) == 0

    bundle = tmp_path / "out" / "regression.default_pass.bundle"
    ir = json.loads((bundle / "ir.scene.json").read_text(encoding="utf-8"))
    assert ir["render"]["fps"] == fps
    assert [(d["start_frame"], d["end_frame"]) for d in ir["dialogue"]] == [
        (round(0.3 * fps), round(0.4 * fps))
    ]
    assert [(d["start_frame"], d["end_frame"]) for d in ir["shots"][0]["dialogue"]] == [
        (0, 0),
        (round(0.1 * fps), round(0.2 * fps)),
    ]
    srt = (bundle / "editorial" / "dialogue.srt").read_text(encoding="utf-8")
    assert "00:00:00,100 --> 00:00:00,200\nACTOR: Shot dialogue." in srt
    assert "00:00:00,300 --> 00:00:00,400\nACTOR: Scene dialogue." in srt

    frames = bundle / "payload" / "frames"
    assert len(list(frames.glob("wide_f*.png"))) == round(0.5 * fps)
    expected_ranges = [(0, 0), (round(0.1 * fps), round(0.2 * fps)), (round(0.3 * fps), round(0.4 * fps))]
    for i in range(round(0.5 * fps)):
        expected = any(start <= i <= end for start, end in expected_ranges)
        assert has_subtitle(frames / f"wide_f{i:04d}.png") == expected, f"frame {i} at {fps} fps"


def test_repeated_fps_overrides_preserve_seconds_and_frame_endpoints(tmp_path):
    raw = raw_scene()
    raw["shots"][0]["duration_s"] = 3
    raw["dialogue"] = [
        {"speaker": "actor", "text": "Mixed.", "start_frame": 3, "end_s": 2.0},
        {"speaker": "actor", "text": "Default end.", "start_s": 0.5},
        {"speaker": "actor", "text": "Frames.", "start_frame": 4, "end_frame": 8},
    ]
    scene = build_pipeline().ingest(write_scene(tmp_path, raw))
    apply_cli_overrides(scene, fps=48)
    assert [(d.start_frame, d.end_frame) for d in scene.dialogue] == [(3, 96), (24, 72), (4, 8)]
    apply_cli_overrides(scene, fps=60, size="80x48")
    assert [(d.start_frame, d.end_frame) for d in scene.dialogue] == [(3, 120), (30, 90), (4, 8)]
    apply_cli_overrides(scene, size="96x54")
    assert [(d.start_frame, d.end_frame) for d in scene.dialogue] == [(3, 120), (30, 90), (4, 8)]
    apply_cli_overrides(scene, fps=24)
    assert [(d.start_frame, d.end_frame) for d in scene.dialogue] == [(3, 48), (12, 36), (4, 8)]


def set_id(raw: dict, kind: str, value: str) -> None:
    if kind == "scene_id":
        raw["scene_id"] = value
    elif kind == "shot":
        raw["shots"][0]["id"] = value
    elif kind == "actor":
        raw["actors"][0]["id"] = value
    elif kind == "prop":
        raw["props"][0]["id"] = value


@pytest.mark.parametrize("kind", ["scene_id", "shot", "actor", "prop"])
@pytest.mark.parametrize("value", UNSAFE_IDS)
def test_ingest_rejects_unsafe_identifiers(tmp_path, kind, value):
    raw = raw_scene()
    set_id(raw, kind, value)
    with pytest.raises(Scene2RenderError):
        build_pipeline().ingest(write_scene(tmp_path, raw))


def mutate_id(scene, kind: str, value: str) -> None:
    if kind == "scene_id":
        scene.scene_id = value
    elif kind == "shot":
        scene.shots[0].id = value
    elif kind == "actor":
        scene.actors[0].id = value
    elif kind == "prop":
        scene.hulls[0].id = value


@pytest.mark.parametrize("target", ["animatronic", "video_tensors", "blender_bpy", "resolve_fusion", "adobe_slots"])
@pytest.mark.parametrize("kind", ["scene_id", "shot"])
@pytest.mark.parametrize("value", ["../escape", "a/b", r"..\win", "/absolute"])
def test_export_rejects_unsafe_identifiers_before_writing(tmp_path, target, kind, value):
    pipe = build_pipeline(device="cpu", target=target)
    scene = pipe.ingest(write_scene(tmp_path, raw_scene()))
    report = pipe.gate(scene)
    out = tmp_path / "out"
    outside = tmp_path / "sentinel"
    outside.write_text("unchanged", encoding="utf-8")
    if target == "animatronic" and kind == "scene_id" and value == "/absolute":
        value = str(tmp_path / "absolute")
    mutate_id(scene, kind, value)
    before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    with pytest.raises(Scene2RenderError):
        pipe.exporter.export(scene, report, out)
    assert not out.exists()
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == before
    assert outside.read_text(encoding="utf-8") == "unchanged"


@pytest.mark.parametrize("kind", ["scene_id", "shot", "actor", "prop"])
def test_direct_emitters_reject_unsafe_identifiers(tmp_path, kind):
    scene = build_pipeline().ingest(write_scene(tmp_path, raw_scene()))
    mutate_id(scene, kind, "../escape")
    out = tmp_path / "out"
    with pytest.raises(Scene2RenderError):
        DefaultPassEmitter().emit(scene, out)
    with pytest.raises(Scene2RenderError):
        write_editorial_handoffs(scene, out)
    pipe = build_pipeline()
    with pytest.raises(Scene2RenderError):
        pipe.export(scene, pipe.gate(scene), out)
    assert not out.exists()


def test_safe_identifiers_export_inside_output(tmp_path):
    raw = raw_scene()
    raw["scene_id"] = "Scene-1.v2"
    raw["shots"][0]["id"] = "wide_01"
    scene = build_pipeline().ingest(write_scene(tmp_path, raw))
    pipe = build_pipeline()
    bundle = pipe.export(scene, pipe.gate(scene), tmp_path / "out")
    assert bundle == tmp_path / "out" / "Scene-1.v2.default_pass.bundle"
    assert (bundle / "payload" / "wide_01.overlay.png").is_file()
    assert verify_bundle(bundle)["ok"]

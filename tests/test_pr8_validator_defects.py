"""regression tests for the review failure on scene2render fold PR #8."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from scene2render.cli import main
from scene2render.emitters.mannequin_3d import resolve_frame_state
from scene2render.errors import Scene2RenderError
from scene2render.factory import build_pipeline
from scene2render.render_settings import apply_cli_overrides

ROOT = Path(__file__).resolve().parent.parent
BASE = Path(__file__).resolve().parent / "fixtures" / "two_shot_dialogue.yaml"


def _load_base() -> dict:
    return yaml.safe_load(BASE.read_text(encoding="utf-8"))


def _write(tmp_path: Path, doc: dict, name: str = "scene.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


def test_sequence_renders_every_frame_of_a_three_second_shot(tmp_path):
    doc = _load_base()
    doc["scene_id"] = "three_second_shot"
    doc["shots"] = [doc["shots"][0]]
    doc["shots"][0]["duration_s"] = 3.0
    doc["shots"][0]["dialogue"] = [
        {"speaker": "actor_a", "text": "late line", "start_s": 2.7, "end_s": 2.9}
    ]
    scene_path = _write(tmp_path, doc)
    pipe = build_pipeline()
    scene = pipe.ingest(scene_path)
    out = tmp_path / "emit"
    pipe.exporter.emitter.emit(scene, out, video_format="mp4")
    frames = sorted((out / "frames").glob("two_shot_f*.png"))
    assert len(frames) == 72
    assert frames[-1].name == "two_shot_f0071.png"


def test_motion_samples_follow_keyframe_numbers_not_list_index(tmp_path):
    doc = _load_base()
    doc["scene_id"] = "late_keys"
    shot = doc["shots"][0]
    shot["duration_s"] = 1.0
    shot["keyframes"] = [
        {"frame": 10, "camera_pos": [0.0, 1.5, 4.2], "look_at": [0.0, 1.3, 0.0]},
        {"frame": 20, "camera_pos": [2.0, 1.5, 4.2], "look_at": [0.0, 1.3, 0.0]},
    ]
    doc["shots"] = [shot]
    scene = build_pipeline().ingest(_write(tmp_path, doc))
    shot_ir = scene.shots[0]
    at_10 = resolve_frame_state(scene, shot_ir, 10)
    at_20 = resolve_frame_state(scene, shot_ir, 20)
    assert at_10.shot.camera.position == pytest.approx((0.0, 1.5, 4.2))
    assert at_20.shot.camera.position == pytest.approx((2.0, 1.5, 4.2))
    at_15 = resolve_frame_state(scene, shot_ir, 15)
    assert at_15.shot.camera.position[0] == pytest.approx(1.0, abs=0.15)


def test_dialogue_seconds_follow_cli_fps_override(tmp_path):
    doc = _load_base()
    doc["scene_id"] = "dialogue_seconds"
    doc["shots"] = [doc["shots"][0]]
    doc["shots"][0]["dialogue"] = [
        {"speaker": "actor_a", "text": "hello", "start_s": 1.0, "end_s": 2.0}
    ]
    scene = build_pipeline().ingest(_write(tmp_path, doc))
    line = scene.shots[0].dialogue[0]
    assert line.start_frame == 24
    assert line.end_frame == 48
    apply_cli_overrides(scene, fps=48)
    line = scene.shots[0].dialogue[0]
    assert line.start_frame == 48
    assert line.end_frame == 96


@pytest.mark.parametrize("bad_id", ["../escape", "..", "a/b", "a\\b", "/abs"])
def test_scene_id_cannot_escape_output_directory(tmp_path, bad_id):
    doc = _load_base()
    doc["scene_id"] = bad_id
    path = _write(tmp_path, doc)
    with pytest.raises(Scene2RenderError):
        build_pipeline().ingest(path)


@pytest.mark.parametrize("bad_id", ["../escape", "..", "a/b", "/abs"])
def test_shot_id_cannot_escape_bundle(tmp_path, bad_id):
    doc = _load_base()
    doc["shots"][0]["id"] = bad_id
    path = _write(tmp_path, doc)
    with pytest.raises(Scene2RenderError):
        build_pipeline().ingest(path)


def test_export_rejects_escaped_scene_before_writing(tmp_path):
    doc = _load_base()
    doc["scene_id"] = "../escaped_scene"
    path = _write(tmp_path, doc)
    out = tmp_path / "out"
    out.mkdir()
    rc = main(["export", str(path), "--output", str(out)])
    assert rc != 0
    assert not (tmp_path / "escaped_scene.default_pass.bundle").exists()
    assert list(out.iterdir()) == []

"""Milestone 4: 4D shaded mannequins, art styles, character appearance, interactions, dialogue, editorial, adobe_slots."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scene2render.cli import main
from scene2render.emitters.mannequin_3d import resolve_frame_state
from scene2render.emitters.media import encode_video
from scene2render.errors import Scene2RenderError
from scene2render.exporters.adobe_slots import AdobeSlotsExporter
from scene2render.exporters.bundle import verify_bundle
from scene2render.factory import build_pipeline
from scene2render.interfaces import TargetExporter

ROOT = Path(__file__).resolve().parent.parent
MOM_CHILD = ROOT / "fixtures" / "mom_and_child.yaml"


def test_mom_and_child_4d_mannequin_and_handoff(tmp_path):
    pipe = build_pipeline(target="animatronic")
    scene = pipe.ingest(MOM_CHILD)
    assert scene.config.configured
    assert scene.config.style == "cel_outline"
    assert scene.config.color_space == "srgb"
    assert scene.actor("mom").appearance.hair == "bun"
    assert scene.actor("mom").appearance.outfit == "dress"
    assert "necklace" in scene.actor("mom").appearance.accessories
    assert "backpack" in scene.actor("child").appearance.accessories

    report = pipe.gate(scene)
    assert not report.errors, [f.to_dict() for f in report.errors]

    # Verify prop moves across time during hand_off
    s0 = resolve_frame_state(scene, scene.shots[0], 2)
    s1 = resolve_frame_state(scene, scene.shots[0], 18)
    assert s0.prop_pos["toy_cup"][0] < s1.prop_pos["toy_cup"][0]
    assert "mom" in s0.active_speakers
    assert "child" in s1.active_speakers

    bundle = pipe.export(scene, report, tmp_path)
    assert verify_bundle(bundle)["ok"]
    assert (bundle / "payload" / "contact_sheet.png").is_file()
    assert (bundle / "payload" / "frames" / "wide_handoff_f0000.png").is_file()
    assert (bundle / "payload" / "frames" / "wide_handoff_f0018.png").is_file()

    # Non-zero depth and varied surface normals on 3D mannequins
    depth = np.asarray(Image.open(bundle / "payload" / "wide_handoff.depth.png"))
    normal = np.asarray(Image.open(bundle / "payload" / "wide_handoff.normal.png"))
    assert int(depth.max()) > 0
    assert len(np.unique(normal.reshape(-1, 3), axis=0)) > 10

    # Editorial handoffs written for dialogue & interactions
    srt = (bundle / "editorial" / "dialogue.srt").read_text(encoding="utf-8")
    assert "MOM: Here is your cup, hold it steady." in srt
    assert "CHILD: Thanks mom!" in srt
    assert "-->" in srt
    edl = (bundle / "editorial" / "cut_list.edl").read_text(encoding="utf-8")
    assert "TITLE: mom_and_child" in edl
    assert "* FROM CLIP NAME: wide_handoff" in edl
    otio = json.loads((bundle / "editorial" / "timeline.otio.json").read_text(encoding="utf-8"))
    assert otio["OTIO_SCHEMA"] == "Timeline.1"
    clips = otio["tracks"]["children"][0]["children"]
    assert len(clips) == 2
    assert any(m["name"].startswith("dialogue:") for m in clips[0]["markers"])
    assert any(m["name"].startswith("interaction:") for m in clips[0]["markers"])


def test_art_styles_render_distinctly(tmp_path):
    base_yaml = MOM_CHILD.read_text(encoding="utf-8")
    images = {}
    for style in ("cel_outline", "storyboard_line", "shaded_3d"):
        p = tmp_path / f"{style}.yaml"
        p.write_text(base_yaml.replace("style: cel_outline", f"style: {style}"), encoding="utf-8")
        pipe = build_pipeline()
        scene = pipe.ingest(p)
        assert scene.config.style == style
        passes = pipe.exporter.emitter.render_shot(scene, scene.shots[0], frame_idx=4)
        images[style] = np.asarray(passes["overlay"])
    assert not np.array_equal(images["cel_outline"], images["storyboard_line"])
    assert not np.array_equal(images["cel_outline"], images["shaded_3d"])
    assert not np.array_equal(images["storyboard_line"], images["shaded_3d"])


def test_orbit_interaction_and_pirate_extensible_accessories(tmp_path):
    scene_yaml = """schema_version: "0.1"
scene_id: pirate_parrot
config:
  style: cel_outline
  color_space: rec709
  coordinates: {units: cm, up_axis: Z, handedness: right}
  quality: {seed: 7, samples: 32, preset: draft}
  lighting: {key_azimuth_deg: 40, key_elevation_deg: 50, fill_ratio: 0.3, rim_ratio: 0.25, ambient: 0.2, background_rgb: [220, 232, 245]}
  tolerances: {action_safe_margin: 0.06, title_safe_margin: 0.12, axis_180_leeway_deg: 6.0, audit_min_iou: 0.55, audit_max_drift: 0.09}
actors:
  - id: captain
    position: [0, 0, 0]
    height: 175
    radius: 25
    facing: [0, -1, 0]
    appearance:
      outfit: coat
      hair: ponytail
      accessories: [pirate_hat, eyepatch, wooden_compass]
props:
  - id: parrot
    shape: sphere
    position: [70, 0, 190]
    size: [22, 22, 22]
    static: false
shots:
  - id: deck_talk
    duration_s: 1.0
    subjects: [captain]
    camera:
      position: [0, -380, 140]
      look_at: [0, 0, 110]
      fov_y_deg: 40.0
    interactions:
      - kind: orbit
        actor_id: captain
        prop_id: parrot
        radius: 80
        height_offset: 30
        turns: 1.0
        start_frame: 0
        end_frame: 23
    dialogue:
      - speaker: captain
        text: "Steady as she goes."
        start_s: 0.0
        end_s: 0.9
"""
    p = tmp_path / "pirate.yaml"
    p.write_text(scene_yaml, encoding="utf-8")
    pipe = build_pipeline()
    scene = pipe.ingest(p)
    assert scene.config.color_space == "rec709"
    assert scene.config.quality.seed == 7
    assert scene.config.tolerances.audit_min_iou == pytest.approx(0.55)
    assert "wooden_compass" in scene.actor("captain").appearance.accessories
    assert scene.frame_source == {"up": "z_up", "handedness": "right", "units": "centimeters"}

    # Parrot orbits in 3D across time around captain
    p0 = resolve_frame_state(scene, scene.shots[0], 0).prop_pos["parrot"]
    p6 = resolve_frame_state(scene, scene.shots[0], 6).prop_pos["parrot"]
    p12 = resolve_frame_state(scene, scene.shots[0], 12).prop_pos["parrot"]
    assert p0[0] > 0.5
    assert p12[0] < -0.5
    assert abs(p6[2]) > 0.5

    # Active speaker ring & custom accessory survive render without error
    passes = pipe.exporter.emitter.render_shot(scene, scene.shots[0], frame_idx=6)
    assert passes["overlay"].size == (320, 180)


def test_jpeg_and_video_export_and_missing_ffmpeg_error(tmp_path, monkeypatch):
    import shutil
    import subprocess

    out_dir = tmp_path / "out"
    has_ffmpeg = shutil.which("ffmpeg") is not None
    args = [
        "export",
        str(MOM_CHILD),
        "--target",
        "animatronic",
        "--image-format",
        "jpeg",
        "-o",
        str(out_dir),
    ]
    if has_ffmpeg:
        args.extend(["--video", "mov"])
    rc = main(args)
    assert rc == 0
    bundle = out_dir / "mom_and_child.default_pass.bundle"
    assert verify_bundle(bundle)["ok"]
    assert (bundle / "payload" / "contact_sheet.jpg").is_file()
    frame0 = bundle / "payload" / "frames" / "wide_handoff_f0000.jpg"
    assert frame0.is_file()
    if has_ffmpeg:
        assert (bundle / "payload" / "animatic.mov").is_file()
        assert (bundle / "payload" / "animatic.mov").stat().st_size > 0
    else:
        seen: list[list[str]] = []

        def fake_run(cmd, **_kw):
            seen.append(list(cmd))
            Path(cmd[-1]).write_bytes(b"ftypqt")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/ffmpeg")
        monkeypatch.setattr("subprocess.run", fake_run)
        mov = encode_video([frame0], tmp_path / "mock_animatic", 24.0, "mov")
        assert mov.is_file() and mov.suffix == ".mov"
        assert seen and seen[0][0] == "/usr/bin/ffmpeg"

    # Clean error when ffmpeg is absent
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(Scene2RenderError, match="ffmpeg"):
        encode_video([frame0], tmp_path / "x.mov", 24.0, "mov")


def test_adobe_slots_exporter_contract_and_metadata(tmp_path):
    assert issubclass(AdobeSlotsExporter, TargetExporter)
    pipe = build_pipeline(target="adobe_slots")
    scene = pipe.ingest(MOM_CHILD)
    report = pipe.gate(scene)
    bundle = pipe.export(scene, report, tmp_path)
    assert verify_bundle(bundle)["ok"]

    manifest = json.loads((bundle / "adobe" / "slot_manifest.json").read_text(encoding="utf-8"))
    assert manifest["verification_status"] == "schema-tested only; not live-app-verified"
    assert manifest["composition"]["color_space"] == "srgb"
    assert manifest["composition"]["style"] == "cel_outline"
    assert len(manifest["shots"]) == 2
    assert len(manifest["dialogue_layers"]) == 3
    assert len(manifest["interaction_markers"]) == 2

    jsx = (bundle / "adobe" / "build_comp.jsx").read_text(encoding="utf-8")
    assert "app.project.items.addComp" in jsx
    assert "comp.layers.addText" in jsx
    assert "MarkerValue" in jsx
    assert jsx.count("(") == jsx.count(")")
    assert jsx.count("{") == jsx.count("}")

    parity = json.loads((bundle / "parity_report.json").read_text(encoding="utf-8"))
    notes = " ".join(e["note"] for e in parity["entries"])
    assert "schema-tested only; not live-app-verified" in notes


def test_other_exporters_carry_m4_metadata(tmp_path):
    for target, rel in (
        ("video_tensors", "tensors/tensor_manifest.json"),
        ("blender_bpy", "blender/scene_payload.json"),
        ("resolve_fusion", "fusion/fusion_manifest.json"),
    ):
        pipe = build_pipeline(target=target)
        scene = pipe.ingest(MOM_CHILD)
        bundle = pipe.export(scene, pipe.gate(scene), tmp_path / target)
        assert verify_bundle(bundle)["ok"]
        doc = json.loads((bundle / rel).read_text(encoding="utf-8"))
        assert doc["scene_config"]["style"] == "cel_outline"
        assert doc["scene_config"]["color_space"] == "srgb"
        assert len(doc["dialogue"]) == 3
        assert len(doc["interactions"]) == 2

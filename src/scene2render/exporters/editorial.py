"""Editorial handoffs: SubRip (.srt), CMX 3600 EDL (.edl), and OTIO-compatible JSON timeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scene2render.ir.identifiers import check_output_tree, validate_scene_identifiers
from scene2render.ir.models import SceneIR, Shot


def format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_smpte(frame: int, fps: float) -> str:
    rate = max(1, int(round(fps)))
    total = max(0, int(frame))
    hours, rem = divmod(total, rate * 3600)
    minutes, rem = divmod(rem, rate * 60)
    secs, f = divmod(rem, rate)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}:{f:02d}"


def _shot_frames(shot: Shot, fps: float) -> int:
    return max(1, int(round(max(shot.duration_s, 1.0 / fps) * fps)))


def build_srt(scene: SceneIR) -> str:
    fps = float(scene.render.fps)
    blocks: list[str] = []
    idx = 1
    offset_f = 0
    for shot in scene.shots:
        for line in scene.all_dialogue(shot):
            t0 = (offset_f + line.start_frame) / fps
            t1 = (offset_f + max(line.end_frame, line.start_frame + 1)) / fps
            blocks.append(f"{idx}\n{format_srt_time(t0)} --> {format_srt_time(t1)}\n{line.speaker.upper()}: {line.text}\n")
            idx += 1
        offset_f += _shot_frames(shot, fps)
    return "\n".join(blocks)


def build_edl(scene: SceneIR) -> str:
    fps = float(scene.render.fps)
    lines = [f"TITLE: {scene.scene_id}", "FCM: NON-DROP FRAME", ""]
    rec_f = 0
    for i, shot in enumerate(scene.shots, start=1):
        dur_f = _shot_frames(shot, fps)
        src_in = format_smpte(0, fps)
        src_out = format_smpte(dur_f, fps)
        rec_in = format_smpte(rec_f, fps)
        rec_out = format_smpte(rec_f + dur_f, fps)
        lines.append(f"{i:03d}  AX       V     C        {src_in} {src_out} {rec_in} {rec_out}")
        lines.append(f"* FROM CLIP NAME: {shot.id}")
        rec_f += dur_f
    return "\n".join(lines) + "\n"


def build_otio(scene: SceneIR) -> dict[str, Any]:
    fps = float(scene.render.fps)
    clips: list[dict[str, Any]] = []
    for shot in scene.shots:
        dur_f = _shot_frames(shot, fps)
        markers: list[dict[str, Any]] = []
        for line in scene.all_dialogue(shot):
            markers.append({
                "OTIO_SCHEMA": "Marker.2",
                "name": f"dialogue:{line.speaker}",
                "color": "YELLOW",
                "marked_range": {
                    "OTIO_SCHEMA": "TimeRange.1",
                    "start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": float(line.start_frame), "rate": fps},
                    "duration": {"OTIO_SCHEMA": "RationalTime.1", "value": float(max(1, line.end_frame - line.start_frame)), "rate": fps},
                },
                "metadata": line.to_dict(),
            })
        for inter in scene.all_interactions(shot):
            markers.append({
                "OTIO_SCHEMA": "Marker.2",
                "name": f"interaction:{inter.kind}:{inter.prop_id}",
                "color": "CYAN",
                "marked_range": {
                    "OTIO_SCHEMA": "TimeRange.1",
                    "start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": float(inter.start_frame), "rate": fps},
                    "duration": {"OTIO_SCHEMA": "RationalTime.1", "value": float(max(1, inter.end_frame - inter.start_frame)), "rate": fps},
                },
                "metadata": inter.to_dict(),
            })
        clips.append({
            "OTIO_SCHEMA": "Clip.2",
            "name": shot.id,
            "source_range": {
                "OTIO_SCHEMA": "TimeRange.1",
                "start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": 0.0, "rate": fps},
                "duration": {"OTIO_SCHEMA": "RationalTime.1", "value": float(dur_f), "rate": fps},
            },
            "markers": markers,
            "metadata": {"cut": shot.cut, "subjects": list(shot.subjects)},
        })
    return {
        "OTIO_SCHEMA": "Timeline.1",
        "name": scene.scene_id,
        "global_start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": 0.0, "rate": fps},
        "metadata": {
            "scene_id": scene.scene_id,
            "fps": fps,
            "width": int(scene.render.width),
            "height": int(scene.render.height),
            "color_space": scene.config.color_space,
            "style": scene.config.style,
        },
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": [
                {
                    "OTIO_SCHEMA": "Track.1",
                    "name": "V1",
                    "kind": "Video",
                    "children": clips,
                }
            ],
        },
    }


def write_editorial_handoffs(scene: SceneIR, bundle_dir: Path) -> list[Path]:
    validate_scene_identifiers(scene)
    check_output_tree(Path(bundle_dir), allow_root_link=True)
    ed_dir = Path(bundle_dir) / "editorial"
    ed_dir.mkdir(parents=True, exist_ok=True)
    srt_path = ed_dir / "dialogue.srt"
    edl_path = ed_dir / "cut_list.edl"
    otio_path = ed_dir / "timeline.otio.json"
    srt_path.write_text(build_srt(scene), encoding="utf-8", newline="\n")
    edl_path.write_text(build_edl(scene), encoding="utf-8", newline="\n")
    otio_path.write_text(json.dumps(build_otio(scene), indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return [srt_path, edl_path, otio_path]

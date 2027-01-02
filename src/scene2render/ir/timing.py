"""Timing: shutter angles, exposure windows, interpolation curves, beat markers.

Pure data and math. This module imports nothing from solvers, emitters, or
exporters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_FPS = 24.0
DEFAULT_SHUTTER_ANGLE_DEG = 180.0
BEAT_KINDS = ("audio", "dialogue", "interaction", "cut")
CURVES = ("linear", "smoothstep", "ease_in", "ease_out")


def _clamp01(u: float) -> float:
    return min(max(float(u), 0.0), 1.0)


def linear(u: float) -> float:
    return _clamp01(u)


def smoothstep(u: float) -> float:
    u = _clamp01(u)
    return u * u * (3.0 - 2.0 * u)


def ease_in(u: float) -> float:
    """quadratic ease-in: slow start, fast end."""
    u = _clamp01(u)
    return u * u


def ease_out(u: float) -> float:
    """quadratic ease-out: fast start, slow end."""
    u = _clamp01(u)
    return 1.0 - (1.0 - u) * (1.0 - u)


def curve(name: str):
    """return the interpolation function named by one of CURVES."""
    table = {"linear": linear, "smoothstep": smoothstep, "ease_in": ease_in, "ease_out": ease_out}
    if name not in table:
        raise ValueError(f"unknown interpolation curve {name!r}")
    return table[name]


def interpolate(a: float, b: float, u: float, name: str = "smoothstep") -> float:
    t = curve(name)(u)
    return float(a) + (float(b) - float(a)) * t


@dataclass(frozen=True)
class TimingSpec:
    """frame rate and shutter. shutter_angle_deg 180 is the film default."""

    fps: float = DEFAULT_FPS
    shutter_angle_deg: float = DEFAULT_SHUTTER_ANGLE_DEG

    def __post_init__(self) -> None:
        if not (self.fps > 0):
            raise ValueError("fps must be positive")
        if not (0.0 < self.shutter_angle_deg <= 360.0):
            raise ValueError("shutter_angle_deg must be greater than 0 and at most 360")

    @property
    def shutter_fraction(self) -> float:
        """fraction of each frame interval the shutter is open."""
        return self.shutter_angle_deg / 360.0

    @property
    def frame_duration_s(self) -> float:
        return 1.0 / self.fps

    @property
    def exposure_s(self) -> float:
        """exposure time of one frame, in seconds."""
        return self.shutter_fraction / self.fps

    def exposure_window(self, frame: int) -> tuple[float, float]:
        """(open, close) time in seconds for a frame, centered on the frame time."""
        center = frame / self.fps
        half = self.exposure_s / 2.0
        return (center - half, center + half)

    def to_dict(self) -> dict[str, float]:
        return {
            "fps": float(self.fps),
            "shutter_angle_deg": float(self.shutter_angle_deg),
            "shutter_fraction": self.shutter_fraction,
            "exposure_s": self.exposure_s,
        }

    @classmethod
    def from_mapping(cls, raw: Any, fps: float = DEFAULT_FPS) -> "TimingSpec":
        if raw is None:
            return cls(fps=fps)
        if not isinstance(raw, dict):
            raise ValueError("timing must be a mapping")
        return cls(
            fps=float(raw.get("fps", fps)),
            shutter_angle_deg=float(raw.get("shutter_angle_deg", DEFAULT_SHUTTER_ANGLE_DEG)),
        )


@dataclass(frozen=True)
class BeatMarker:
    """one timed beat on the scene timeline, in global frames."""

    frame: int
    time_s: float
    kind: str
    label: str = ""
    actor_id: str | None = None
    shot_id: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in BEAT_KINDS:
            raise ValueError(f"unknown beat kind {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "frame": int(self.frame),
            "time_s": round(float(self.time_s), 6),
            "kind": self.kind,
            "label": self.label,
        }
        if self.actor_id is not None:
            out["actor_id"] = self.actor_id
        if self.shot_id is not None:
            out["shot_id"] = self.shot_id
        return out


def shot_offsets(scene: Any, fps: float) -> dict[str, int]:
    """global start frame of each shot: earlier shot durations accumulate."""
    offsets: dict[str, int] = {}
    cursor = 0
    for shot in scene.shots:
        offsets[shot.id] = cursor
        cursor += int(round(float(shot.duration_s) * fps))
    return offsets


def extract_beat_markers(scene: Any, fps: float | None = None, timing: Any = None) -> list[BeatMarker]:
    """dialogue, interaction, cut, and declared audio beats, in timeline order.

    Dialogue and interaction frames are shot-local, as authored; they are
    shifted by the shot's global start. Scene-level entries with a shot_id
    are placed in that shot; without one they are already global. Each shot
    after the first starts with a cut beat. Audio beats come from the
    timing block's beat_markers (kind "audio"), which are global frames.
    """
    if fps is None:
        fps = float(getattr(getattr(scene, "render", None), "fps", DEFAULT_FPS) or DEFAULT_FPS)
    offsets = shot_offsets(scene, fps)
    markers: list[BeatMarker] = []

    def add(frame: int, kind: str, label: str, actor_id: str | None, shot_id: str | None) -> None:
        markers.append(BeatMarker(int(frame), int(frame) / fps, kind, label, actor_id, shot_id))

    for index, shot in enumerate(scene.shots):
        if index > 0:
            add(offsets[shot.id], "cut", shot.cut, None, shot.id)

    shot_ids = {s.id for s in scene.shots}

    def place(local_frame: int, shot_id: str | None) -> tuple[int, str | None]:
        if shot_id is not None and shot_id in offsets:
            return offsets[shot_id] + int(local_frame), shot_id
        return int(local_frame), shot_id

    seen_dialogue: set[tuple] = set()
    for shot in [None, *scene.shots]:
        for line in scene.all_dialogue(shot):
            key = (line.speaker, line.text, line.start_frame, line.end_frame, line.shot_id)
            if key in seen_dialogue:
                continue
            seen_dialogue.add(key)
            frame, sid = place(line.start_frame, line.shot_id)
            add(frame, "dialogue", line.text, line.speaker, sid)

    seen_inter: set[tuple] = set()
    for shot in [None, *scene.shots]:
        for it in scene.all_interactions(shot):
            key = (it.kind, it.actor_id, it.prop_id, it.start_frame, it.end_frame, it.shot_id)
            if key in seen_inter:
                continue
            seen_inter.add(key)
            frame, sid = place(it.start_frame, it.shot_id)
            add(frame, "interaction", f"{it.kind}:{it.prop_id}", it.actor_id, sid)

    declared = timing
    if declared is None:
        declared = getattr(scene, "timing", None)
    if isinstance(declared, dict):
        declared = declared.get("beat_markers", [])
    for item in declared or []:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind", "audio"))
        if kind != "audio":
            continue
        if "frame" in item:
            frame = int(item["frame"])
        elif "time_s" in item:
            frame = int(round(float(item["time_s"]) * fps))
        else:
            continue
        sid = str(item["shot_id"]) if item.get("shot_id") in shot_ids else None
        add(frame, "audio", str(item.get("label", "")), item.get("actor_id"), sid)

    order = {k: i for i, k in enumerate(BEAT_KINDS)}
    markers.sort(key=lambda m: (m.frame, order[m.kind], m.label))
    return markers

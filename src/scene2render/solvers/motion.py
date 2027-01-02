"""camera motion: deterministic keyframe sampling for moving shots."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace

from scene2render.ir.models import SceneIR, Shot, Vec3

# Frame rate used to turn a shot duration into a frame count when a shot has
# no explicit keyframe range beyond its duration.
FRAME_RATE = 24
INTERPOLATIONS = ("smoothstep", "linear")


@dataclass(frozen=True)
class FrameSample:
    """camera pose and subject positions at one frame of a shot."""

    frame: int
    camera_pos: Vec3
    look_at: Vec3
    fov_deg: float
    focus_distance: float | None = None
    f_stop: float | None = None
    subject_positions: dict[str, Vec3] = field(default_factory=dict)

    def to_dict(self) -> dict:
        out: dict = {
            "frame": self.frame,
            "camera_pos": [round(c, 9) for c in self.camera_pos],
            "look_at": [round(c, 9) for c in self.look_at],
            "fov_deg": round(self.fov_deg, 9),
            "subject_positions": {k: [round(c, 9) for c in v] for k, v in sorted(self.subject_positions.items())},
        }
        if self.focus_distance is not None:
            out["focus_distance"] = round(self.focus_distance, 9)
        if self.f_stop is not None:
            out["f_stop"] = round(self.f_stop, 9)
        return out


class MotionSolver(ABC):
    """samples a shot's motion path into per-frame camera poses."""

    name: str = "motion"

    @abstractmethod
    def sample_shot_frames(self, scene: SceneIR, shot: Shot) -> list[FrameSample]:
        """return one sample per frame, in frame order."""


def smoothstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp3(a: Vec3, b: Vec3, t: float) -> Vec3:
    return (_lerp(a[0], b[0], t), _lerp(a[1], b[1], t), _lerp(a[2], b[2], t))


def _lerp_opt(a: float | None, b: float | None, t: float) -> float | None:
    if a is None and b is None:
        return None
    if a is None:
        return b
    if b is None:
        return a
    return _lerp(a, b, t)


def rest_positions(scene: SceneIR) -> dict[str, Vec3]:
    return {h.id: h.transform.position for h in scene.all_hulls()}


class DeterministicMotionSolver(MotionSolver):
    """keyframe interpolation with no randomness and fixed frame order.

    Between two keyframes the blend is smoothstep (default) or linear.
    Frames before the first key or after the last hold that key. a shot
    without keyframes yields one sample: its static camera.
    """

    name = "deterministic_motion"

    def __init__(self, interpolation: str = "smoothstep") -> None:
        if interpolation not in INTERPOLATIONS:
            raise ValueError(f"unknown interpolation {interpolation}")
        self.interpolation = interpolation

    def _blend(self, u: float) -> float:
        return smoothstep(u) if self.interpolation == "smoothstep" else min(max(u, 0.0), 1.0)

    def sample_shot_frames(self, scene: SceneIR, shot: Shot) -> list[FrameSample]:
        rest = rest_positions(scene)
        optics = shot.camera.optics
        base_focus = optics.focus_distance_m if optics is not None else None
        base_stop = optics.f_stop if optics is not None else None
        keys = sorted(shot.keyframes, key=lambda k: k.frame)
        if not keys:
            return [
                FrameSample(
                    frame=0,
                    camera_pos=shot.camera.position,
                    look_at=shot.camera.look_at,
                    fov_deg=shot.camera.fov_y_deg,
                    focus_distance=base_focus,
                    f_stop=base_stop,
                    subject_positions=dict(rest),
                )
            ]

        def key_state(k) -> dict:
            positions = dict(rest)
            for sid, off in k.subject_offsets.items():
                if sid in positions:
                    p = positions[sid]
                    positions[sid] = (p[0] + off[0], p[1] + off[1], p[2] + off[2])
            return {
                "camera_pos": k.camera_pos,
                "look_at": k.look_at,
                "fov_deg": k.fov_deg if k.fov_deg is not None else shot.camera.fov_y_deg,
                "focus_distance": k.focus_distance if k.focus_distance is not None else base_focus,
                "f_stop": k.f_stop if k.f_stop is not None else base_stop,
                "positions": positions,
            }

        states = [key_state(k) for k in keys]
        first, last = keys[0].frame, keys[-1].frame
        out: list[FrameSample] = []
        seg = 0
        for frame in range(first, last + 1):
            while seg + 1 < len(keys) - 1 and frame > keys[seg + 1].frame:
                seg += 1
            if frame <= first or len(keys) == 1:
                a = b = states[0]
                t = 0.0
            elif frame >= last:
                a = b = states[-1]
                t = 0.0
            else:
                a, b = states[seg], states[seg + 1]
                span = keys[seg + 1].frame - keys[seg].frame
                t = self._blend((frame - keys[seg].frame) / span) if span > 0 else 0.0
            positions = {sid: _lerp3(p, b["positions"].get(sid, p), t) for sid, p in a["positions"].items()}
            out.append(
                FrameSample(
                    frame=frame,
                    camera_pos=_lerp3(a["camera_pos"], b["camera_pos"], t),
                    look_at=_lerp3(a["look_at"], b["look_at"], t),
                    fov_deg=_lerp(a["fov_deg"], b["fov_deg"], t),
                    focus_distance=_lerp_opt(a["focus_distance"], b["focus_distance"], t),
                    f_stop=_lerp_opt(a["f_stop"], b["f_stop"], t),
                    subject_positions=positions,
                )
            )
        return out


def shot_at_sample(scene: SceneIR, shot: Shot, sample: FrameSample) -> tuple[SceneIR, Shot]:
    """copy of the scene and shot posed at one sampled frame."""
    posed_scene = copy.deepcopy(scene)
    for hull in posed_scene.all_hulls():
        if hull.id in sample.subject_positions:
            hull.transform.position = sample.subject_positions[hull.id]
    posed_shot = next(s for s in posed_scene.shots if s.id == shot.id)
    posed_shot.camera = replace(
        posed_shot.camera,
        position=sample.camera_pos,
        look_at=sample.look_at,
        fov_y_deg=sample.fov_deg,
    )
    return posed_scene, posed_shot

"""Canonical scene primitives: right-handed, Y-up, meters, seconds."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from scene2render.render_settings import RenderSettings
from scene2render.scene_config import SceneConfig

Vec3 = tuple[float, float, float]

DISOCCLUSION_POLICIES = ("lock_to_cache", "per_shot_synth", "hybrid_budgeted")
LIGHTING_PROVENANCE = ("baked", "dynamic", "inferred")
PROVENANCE_SOURCES = ("measured", "computed", "estimated", "downgraded")
INTERACTION_KINDS = ("hold", "hand_off", "place", "look_at", "orbit")
OUTFIT_KINDS = ("casual", "dress", "coat", "tunic")
HAIR_KINDS = ("none", "short", "long", "bun", "ponytail")


def vec3(value: Any, what: str = "vector") -> Vec3:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{what} must be three numbers")
    return (float(value[0]), float(value[1]), float(value[2]))


@dataclass
class Transform:
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation_deg: Vec3 = (0.0, 0.0, 0.0)
    scale: Vec3 = (1.0, 1.0, 1.0)

    def to_dict(self) -> dict:
        return {"position": list(self.position), "rotation_deg": list(self.rotation_deg), "scale": list(self.scale)}


@dataclass
class Hull:
    id: str
    shape: str = "box"
    transform: Transform = field(default_factory=Transform)
    size: Vec3 = (1.0, 1.0, 1.0)
    radius: float = 0.3
    height: float = 1.0
    static: bool = True
    kind: str = "prop"
    color_rgb: tuple[int, int, int] | None = None

    def bounds(self) -> tuple[Vec3, Vec3]:
        """Axis-aligned bounds in world space. Position is the base center."""
        px, py, pz = self.transform.position
        sx, sy, sz = self.transform.scale
        if self.shape == "capsule":
            hx = hz = self.radius * max(sx, sz)
            h = self.height * sy
        else:
            hx = self.size[0] * sx / 2.0
            h = self.size[1] * sy
            hz = self.size[2] * sz / 2.0
        return (px - hx, py, pz - hz), (px + hx, py + h, pz + hz)

    def center(self) -> Vec3:
        lo, hi = self.bounds()
        return ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2)

    def to_dict(self) -> dict:
        out: dict[str, Any] = {
            "id": self.id,
            "shape": self.shape,
            "transform": self.transform.to_dict(),
            "size": list(self.size),
            "radius": self.radius,
            "height": self.height,
            "static": self.static,
        }
        if self.kind != "prop":
            out["kind"] = self.kind
        if self.color_rgb is not None:
            out["color_rgb"] = list(self.color_rgb)
        return out


@dataclass
class CharacterAppearance:
    """Optional character visual identifiers for 3D mannequins and downstream manifests."""

    outfit: str = "casual"
    hair: str = "none"
    accessories: list[str] = field(default_factory=list)
    color_rgb: tuple[int, int, int] | None = None

    @property
    def is_default(self) -> bool:
        return self.outfit == "casual" and self.hair == "none" and not self.accessories and self.color_rgb is None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "outfit": self.outfit,
            "hair": self.hair,
            "accessories": list(self.accessories),
        }
        if self.color_rgb is not None:
            out["color_rgb"] = list(self.color_rgb)
        return out


@dataclass
class Actor:
    id: str
    hull: Hull
    facing: Vec3 = (0.0, 0.0, -1.0)
    look_at: str | None = None
    gaze_yaw_limit_deg: float = 70.0
    gaze_pitch_limit_deg: float = 40.0
    gaze: Vec3 | None = None
    appearance_bank: str | None = None
    appearance: CharacterAppearance = field(default_factory=CharacterAppearance)

    def eye(self) -> Vec3:
        lo, hi = self.hull.bounds()
        c = self.hull.center()
        return (c[0], lo[1] + 0.92 * (hi[1] - lo[1]), c[2])

    def to_dict(self) -> dict:
        out: dict[str, Any] = {
            "id": self.id,
            "hull": self.hull.to_dict(),
            "facing": list(self.facing),
            "gaze_limits_deg": {"yaw": self.gaze_yaw_limit_deg, "pitch": self.gaze_pitch_limit_deg},
        }
        if self.look_at:
            out["look_at"] = self.look_at
        if self.gaze is not None:
            out["gaze"] = list(self.gaze)
        if self.appearance_bank:
            out["appearance_bank"] = self.appearance_bank
        if not self.appearance.is_default:
            out["appearance"] = self.appearance.to_dict()
        return out


@dataclass
class Interaction:
    """Time-bounded interaction between an actor and a prop/companion."""

    kind: str
    actor_id: str
    prop_id: str
    start_frame: int = 0
    end_frame: int = 0
    target_actor_id: str | None = None
    position: Vec3 | None = None
    radius: float | None = None
    height_offset: float | None = None
    turns: float | None = None
    shot_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "actor_id": self.actor_id,
            "prop_id": self.prop_id,
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
        }
        if self.target_actor_id is not None:
            out["target_actor_id"] = self.target_actor_id
        if self.position is not None:
            out["position"] = list(self.position)
        if self.radius is not None:
            out["radius"] = float(self.radius)
        if self.height_offset is not None:
            out["height_offset"] = float(self.height_offset)
        if self.turns is not None:
            out["turns"] = float(self.turns)
        if self.shot_id is not None:
            out["shot_id"] = self.shot_id
        return out


@dataclass
class DialogueLine:
    """Timed dialogue line with speaker and optional listener."""

    speaker: str
    text: str
    start_frame: int
    end_frame: int
    listener: str | None = None
    shot_id: str | None = None
    # Retain authored timing so a later frame-rate override can recompute frames.
    start_s: float | None = None
    end_s: float | None = None
    default_end: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "speaker": self.speaker,
            "text": self.text,
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
        }
        if self.listener is not None:
            out["listener"] = self.listener
        if self.shot_id is not None:
            out["shot_id"] = self.shot_id
        return out


@dataclass
class Optics:
    """Optional thin-lens parameters for a camera. Distances in meters."""

    focal_length_mm: float | None = None
    sensor_width_mm: float | None = None
    focus_distance_m: float | None = None
    f_stop: float | None = None
    lens_model: str | None = None

    def to_dict(self) -> dict:
        out: dict[str, Any] = {}
        for key in ("focal_length_mm", "sensor_width_mm", "focus_distance_m", "f_stop", "lens_model"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        return out


@dataclass
class Keyframe:
    """One camera (and optional subject) key on a shot's motion path."""

    frame: int
    camera_pos: Vec3
    look_at: Vec3
    fov_deg: float | None = None
    focus_distance: float | None = None
    f_stop: float | None = None
    subject_offsets: dict[str, Vec3] = field(default_factory=dict)

    def to_dict(self) -> dict:
        out: dict[str, Any] = {
            "frame": self.frame,
            "camera_pos": list(self.camera_pos),
            "look_at": list(self.look_at),
        }
        if self.fov_deg is not None:
            out["fov_deg"] = self.fov_deg
        if self.focus_distance is not None:
            out["focus_distance"] = self.focus_distance
        if self.f_stop is not None:
            out["f_stop"] = self.f_stop
        if self.subject_offsets:
            out["subject_offsets"] = {k: list(v) for k, v in sorted(self.subject_offsets.items())}
        return out


@dataclass
class Camera:
    position: Vec3
    look_at: Vec3
    fov_y_deg: float = 40.0
    aspect: float = 16.0 / 9.0
    near: float = 0.05
    far: float = 1000.0
    projection: str = "pinhole"
    roll_deg: float = 0.0
    optics: Optics | None = None

    def to_dict(self) -> dict:
        out: dict[str, Any] = {
            "position": list(self.position),
            "look_at": list(self.look_at),
            "fov_y_deg": self.fov_y_deg,
            "aspect": self.aspect,
            "near": self.near,
            "far": self.far,
            "projection": self.projection,
            "roll_deg": self.roll_deg,
        }
        if self.optics is not None:
            out["optics"] = self.optics.to_dict()
        return out


@dataclass
class Shot:
    id: str
    camera: Camera
    subjects: list[str] = field(default_factory=list)
    duration_s: float = 1.0
    cut: str = "hard"
    keyframes: list[Keyframe] = field(default_factory=list)
    interactions: list[Interaction] = field(default_factory=list)
    dialogue: list[DialogueLine] = field(default_factory=list)

    @property
    def has_motion(self) -> bool:
        return len(self.keyframes) >= 2

    def to_dict(self) -> dict:
        out: dict[str, Any] = {
            "id": self.id,
            "camera": self.camera.to_dict(),
            "subjects": list(self.subjects),
            "duration_s": self.duration_s,
            "cut": self.cut,
        }
        if self.keyframes:
            out["keyframes"] = [k.to_dict() for k in self.keyframes]
        if self.interactions:
            out["interactions"] = [i.to_dict() for i in self.interactions]
        if self.dialogue:
            out["dialogue"] = [d.to_dict() for d in self.dialogue]
        return out


@dataclass
class Relation:
    kind: str
    from_id: str
    to_id: str

    def to_dict(self) -> dict:
        return {"kind": self.kind, "from": self.from_id, "to": self.to_id}


@dataclass
class Provenance:
    field_name: str
    source: str
    confidence: float = 1.0
    note: str = ""

    def to_dict(self) -> dict:
        return {"field": self.field_name, "source": self.source, "confidence": self.confidence, "note": self.note}


@dataclass
class LightingProvenance:
    provenance: str = "inferred"
    environment_ref: str | None = None

    def to_dict(self) -> dict:
        out: dict[str, Any] = {"provenance": self.provenance}
        if self.environment_ref:
            out["environment_ref"] = self.environment_ref
        return out


@dataclass
class DisocclusionPolicy:
    mode: str = "per_shot_synth"

    def to_dict(self) -> dict:
        return {"mode": self.mode}


@dataclass
class SceneIR:
    scene_id: str
    actors: list[Actor] = field(default_factory=list)
    hulls: list[Hull] = field(default_factory=list)
    shots: list[Shot] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    axis_subjects: tuple[str, str] | None = None
    frame_source: dict[str, str] = field(default_factory=dict)
    drift_tags: list[str] = field(default_factory=list)
    provenance: list[Provenance] = field(default_factory=list)
    lighting: LightingProvenance = field(default_factory=LightingProvenance)
    disocclusion: DisocclusionPolicy = field(default_factory=DisocclusionPolicy)
    license: dict[str, str] = field(default_factory=dict)
    severity_overrides: dict[str, str] = field(default_factory=dict)
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    schema_version: str = "0.1"
    render: RenderSettings = field(default_factory=RenderSettings)
    config: SceneConfig = field(default_factory=SceneConfig)
    interactions: list[Interaction] = field(default_factory=list)
    dialogue: list[DialogueLine] = field(default_factory=list)

    def actor(self, actor_id: str) -> Actor | None:
        for a in self.actors:
            if a.id == actor_id:
                return a
        return None

    def all_hulls(self) -> list[Hull]:
        return [a.hull for a in self.actors] + list(self.hulls)

    def all_interactions(self, shot: Shot | None = None) -> list[Interaction]:
        if shot is None:
            out = list(self.interactions)
            for s in self.shots:
                out.extend(s.interactions)
            return out
        return [i for i in self.interactions if i.shot_id in (None, shot.id)] + list(shot.interactions)

    def all_dialogue(self, shot: Shot | None = None) -> list[DialogueLine]:
        if shot is None:
            out = list(self.dialogue)
            for s in self.shots:
                out.extend(s.dialogue)
            return out
        return [d for d in self.dialogue if d.shot_id in (None, shot.id)] + list(shot.dialogue)

    def to_dict(self) -> dict:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "scene_id": self.scene_id,
            "frame": {
                "up": "y_up",
                "handedness": "right",
                "units": "meters",
                "time_units": "seconds",
                "source": dict(self.frame_source),
                "drift_tags": list(self.drift_tags),
            },
            "actors": [a.to_dict() for a in self.actors],
            "hulls": [h.to_dict() for h in self.hulls],
            "shots": [s.to_dict() for s in self.shots],
            "relations": [r.to_dict() for r in self.relations],
            "lighting": self.lighting.to_dict(),
            "disocclusion_policy": self.disocclusion.mode,
            "provenance": [p.to_dict() for p in self.provenance],
        }
        if self.axis_subjects:
            out["axis"] = {"subjects": list(self.axis_subjects)}
        if self.license:
            out["license"] = dict(self.license)
        if self.severity_overrides:
            out["severity_overrides"] = dict(self.severity_overrides)
        if self.diagnostics:
            out["diagnostics"] = list(self.diagnostics)
        if not self.render.is_default:
            out["render"] = self.render.to_dict()
        if self.config.configured:
            out["config"] = self.config.to_dict()
        if self.interactions:
            out["interactions"] = [i.to_dict() for i in self.interactions]
        if self.dialogue:
            out["dialogue"] = [d.to_dict() for d in self.dialogue]
        return out

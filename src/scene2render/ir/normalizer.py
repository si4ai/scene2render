"""FrameNormalizer: upstream axes, handedness, and units to the canonical frame."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from scene2render.errors import Scene2RenderError
from scene2render.interfaces import FrameNormalizer
from scene2render.ir.models import (
    HAIR_KINDS,
    INTERACTION_KINDS,
    OUTFIT_KINDS,
    Actor,
    Camera,
    CharacterAppearance,
    DialogueLine,
    DisocclusionPolicy,
    Hull,
    Interaction,
    Keyframe,
    LightingProvenance,
    Optics,
    Provenance,
    Relation,
    SceneIR,
    Shot,
    Transform,
    Vec3,
    vec3,
)
from scene2render.render_settings import resolve_render
from scene2render.scene_config import resolve_scene_config

UNIT_TO_METERS = {"meters": 1.0, "centimeters": 0.01, "millimeters": 0.001, "feet": 0.3048}


def _opt_float(value: Any, what: str) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise Scene2RenderError(f"{what} must be a number") from exc


def _opt_rgb(value: Any, what: str) -> tuple[int, int, int] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise Scene2RenderError(f"{what} must be three integers 0..255")
    out = [int(c) for c in value]
    if any(c < 0 or c > 255 for c in out):
        raise Scene2RenderError(f"{what} must be between 0 and 255")
    return (out[0], out[1], out[2])



def _require_path_id(value: str, what: str) -> str:
    """reject identifiers that would escape an output directory when used in a path."""
    if (
        not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or "\x00" in value
        or Path(value).is_absolute()
    ):
        raise Scene2RenderError(f"{what} is not a safe path identifier: {value!r}")
    return value


def _parse_appearance(raw: Any, actor_id: str) -> CharacterAppearance:
    if raw is None:
        return CharacterAppearance()
    if not isinstance(raw, dict):
        raise Scene2RenderError(f"actor {actor_id} appearance must be a mapping")
    outfit = str(raw.get("outfit", "casual")).strip().lower()
    if outfit not in OUTFIT_KINDS:
        raise Scene2RenderError(f"actor {actor_id} unsupported outfit {outfit!r}")
    hair = str(raw.get("hair", "none")).strip().lower()
    if hair not in HAIR_KINDS:
        raise Scene2RenderError(f"actor {actor_id} unsupported hair {hair!r}")
    acc_raw = raw.get("accessories") or []
    if not isinstance(acc_raw, list):
        raise Scene2RenderError(f"actor {actor_id} accessories must be a list")
    accessories = [str(a).strip() for a in acc_raw if str(a).strip()]
    color = _opt_rgb(raw.get("color_rgb"), f"actor {actor_id} appearance.color_rgb")
    return CharacterAppearance(outfit=outfit, hair=hair, accessories=accessories, color_rgb=color)


def _parse_interactions(
    raw_list: Any,
    conv: Callable[[Any, str], Vec3],
    scale: float,
    shot_id: str | None = None,
) -> list[Interaction]:
    if not raw_list:
        return []
    if not isinstance(raw_list, list):
        raise Scene2RenderError("interactions must be a list")
    out: list[Interaction] = []
    for item in raw_list:
        if not isinstance(item, dict):
            raise Scene2RenderError("each interaction must be a mapping")
        kind = str(item.get("kind", "")).strip().lower()
        if kind not in INTERACTION_KINDS:
            raise Scene2RenderError(f"unsupported interaction kind {kind!r}")
        actor_id = str(item.get("actor_id") or "")
        prop_id = str(item.get("prop_id") or "")
        if not actor_id or not prop_id:
            raise Scene2RenderError("interaction requires actor_id and prop_id")
        start_f = int(item.get("start_frame", 0))
        end_f = int(item.get("end_frame", start_f))
        if start_f < 0 or end_f < start_f:
            raise Scene2RenderError(f"interaction frame range invalid: {start_f}..{end_f}")
        pos = conv(item["position"], "interaction position") if item.get("position") is not None else None
        radius = _opt_float(item.get("radius"), "interaction radius")
        height_off = _opt_float(item.get("height_offset"), "interaction height_offset")
        turns = _opt_float(item.get("turns"), "interaction turns")
        out.append(
            Interaction(
                kind=kind,
                actor_id=actor_id,
                prop_id=prop_id,
                start_frame=start_f,
                end_frame=end_f,
                target_actor_id=str(item["target_actor_id"]) if item.get("target_actor_id") else None,
                position=pos,
                radius=None if radius is None else radius * scale,
                height_offset=None if height_off is None else height_off * scale,
                turns=turns,
                shot_id=str(item["shot_id"]) if item.get("shot_id") else shot_id,
            )
        )
    return out


def _parse_dialogue(raw_list: Any, fps: float, shot_id: str | None = None) -> list[DialogueLine]:
    if not raw_list:
        return []
    if not isinstance(raw_list, list):
        raise Scene2RenderError("dialogue must be a list")
    out: list[DialogueLine] = []
    for item in raw_list:
        if not isinstance(item, dict):
            raise Scene2RenderError("each dialogue line must be a mapping")
        speaker = str(item.get("speaker") or "")
        text = str(item.get("text") or "")
        if not speaker or not text:
            raise Scene2RenderError("dialogue line requires speaker and text")
        start_s = None
        end_s = None
        end_default_1s = False
        if "start_frame" in item:
            sf = int(item["start_frame"])
        elif "start_s" in item:
            start_s = float(item["start_s"])
            sf = int(round(start_s * fps))
        else:
            sf = 0
        if "end_frame" in item:
            ef = int(item["end_frame"])
        elif "end_s" in item:
            end_s = float(item["end_s"])
            ef = int(round(end_s * fps))
        else:
            end_default_1s = True
            ef = sf + int(round(fps))
        if sf < 0 or ef < sf:
            raise Scene2RenderError(f"dialogue frame range invalid: {sf}..{ef}")
        out.append(
            DialogueLine(
                speaker=speaker,
                text=text,
                start_frame=sf,
                end_frame=ef,
                listener=str(item["listener"]) if item.get("listener") else None,
                shot_id=str(item["shot_id"]) if item.get("shot_id") else shot_id,
                start_s=start_s,
                end_s=end_s,
                end_default_1s=end_default_1s,
            )
        )
    return out


def _parse_optics(cam: dict, shot_id: str, scale: float) -> Optics | None:
    raw_opt = cam.get("optics")
    if raw_opt is None:
        return None
    if not isinstance(raw_opt, dict):
        raise Scene2RenderError(f"shot {shot_id} camera optics must be a mapping")
    focus = _opt_float(raw_opt.get("focus_distance_m"), "focus_distance_m")
    optics = Optics(
        focal_length_mm=_opt_float(raw_opt.get("focal_length_mm"), "focal_length_mm"),
        sensor_width_mm=_opt_float(raw_opt.get("sensor_width_mm"), "sensor_width_mm"),
        focus_distance_m=None if focus is None else focus * scale,
        f_stop=_opt_float(raw_opt.get("f_stop"), "f_stop"),
        lens_model=str(raw_opt["lens_model"]) if raw_opt.get("lens_model") is not None else None,
    )
    for key in ("focal_length_mm", "sensor_width_mm", "focus_distance_m", "f_stop"):
        value = getattr(optics, key)
        if value is not None and value <= 0:
            raise Scene2RenderError(f"shot {shot_id} optics {key} must be positive")
    return optics


def _parse_keyframes(item: dict, shot_id: str, conv: Callable[[Any, str], Vec3], scale: float) -> list[Keyframe]:
    raw_keys = item.get("keyframes")
    if raw_keys is None:
        return []
    if not isinstance(raw_keys, list):
        raise Scene2RenderError(f"shot {shot_id} keyframes must be a list")
    keys: list[Keyframe] = []
    for k in raw_keys:
        if not isinstance(k, dict) or "frame" not in k or "camera_pos" not in k or "look_at" not in k:
            raise Scene2RenderError(f"shot {shot_id} keyframes need frame, camera_pos, and look_at")
        frame = k["frame"]
        if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
            raise Scene2RenderError(f"shot {shot_id} keyframe frame must be a non-negative integer")
        offsets_raw = k.get("subject_offsets") or {}
        if not isinstance(offsets_raw, dict):
            raise Scene2RenderError(f"shot {shot_id} keyframe subject_offsets must be a mapping")
        offsets = {str(sid): conv(off, f"shot {shot_id} subject offset {sid}") for sid, off in offsets_raw.items()}
        focus = _opt_float(k.get("focus_distance"), "keyframe focus_distance")
        keys.append(
            Keyframe(
                frame=frame,
                camera_pos=conv(k["camera_pos"], "keyframe camera_pos"),
                look_at=conv(k["look_at"], "keyframe look_at"),
                fov_deg=_opt_float(k.get("fov_deg"), "keyframe fov_deg"),
                focus_distance=None if focus is None else focus * scale,
                f_stop=_opt_float(k.get("f_stop"), "keyframe f_stop"),
                subject_offsets=offsets,
            )
        )
    frames = [k.frame for k in keys]
    if frames != sorted(frames) or len(set(frames)) != len(frames):
        raise Scene2RenderError(f"shot {shot_id} keyframes must have strictly increasing frames")
    return keys


class DefaultFrameNormalizer(FrameNormalizer):
    def normalize(self, raw: dict[str, Any]) -> SceneIR:
        version = str(raw.get("schema_version", "0.1"))
        if version not in {"0.1", "0.0"}:
            raise Scene2RenderError(f"unsupported schema_version {version}")
        scene_id = raw.get("scene_id") or raw.get("id")
        if not isinstance(scene_id, str) or not scene_id:
            raise Scene2RenderError("scene_id is required")
        _require_path_id(scene_id, "scene_id")

        config = resolve_scene_config(raw.get("config"))
        render = resolve_render(raw.get("render"))

        frame = raw.get("frame")
        if frame is None and config.configured:
            frame = config.coordinates.frame_dict()
        elif frame is None:
            frame = {}
        if not isinstance(frame, dict):
            raise Scene2RenderError("frame must be a mapping")
        up = str(frame.get("up", "y_up"))
        handed = str(frame.get("handedness", "right"))
        units = str(frame.get("units", "meters"))
        if up not in {"y_up", "z_up"}:
            raise Scene2RenderError(f"unsupported up axis {up}")
        if handed not in {"right", "left"}:
            raise Scene2RenderError(f"unsupported handedness {handed}")
        if units not in UNIT_TO_METERS:
            raise Scene2RenderError(f"unsupported units {units}")
        scale = UNIT_TO_METERS[units]

        tags: list[str] = []
        prov: list[Provenance] = []
        if up == "z_up":
            tags.append("axis:z_up_to_y_up")
        if handed == "left":
            tags.append("handedness:left_to_right")
        if units != "meters":
            tags.append(f"units:{units}_to_meters")
        prov.append(Provenance("frame", "computed" if tags else "measured", 1.0, ", ".join(tags) or "already canonical"))

        def conv(v: Any, what: str) -> Vec3:
            x, y, z = vec3(v, what)
            if up == "z_up":
                x, y, z = x, z, -y
            if handed == "left":
                x = -x
            return (x * scale, y * scale, z * scale)

        def conv_dir(v: Any, what: str) -> Vec3:
            x, y, z = vec3(v, what)
            if up == "z_up":
                x, y, z = x, z, -y
            if handed == "left":
                x = -x
            return (x, y, z)

        actors = self._parse_actors(raw.get("actors") or [], conv, conv_dir, scale)
        raw_hulls = list(raw.get("hulls") or []) + list(raw.get("props") or [])
        hulls = self._parse_hulls(raw_hulls, conv, scale)
        shots = self._parse_shots(raw.get("shots") or [], conv, scale, render.fps)
        if not shots:
            raise Scene2RenderError("at least one shot is required")

        relations = [
            Relation(str(r.get("kind", "look_at")), str(r["from"]), str(r["to"]))
            for r in raw.get("relations") or []
        ]
        axis = raw.get("axis") or {}
        subjects = axis.get("subjects") if isinstance(axis, dict) else None
        axis_subjects = (str(subjects[0]), str(subjects[1])) if subjects and len(subjects) == 2 else None

        lighting_raw = raw.get("lighting") or {}
        lighting = LightingProvenance(
            provenance=str(lighting_raw.get("provenance", "inferred")),
            environment_ref=lighting_raw.get("environment_ref"),
        )
        disocc = str(raw.get("disocclusion_policy", "per_shot_synth"))
        lic = raw.get("license") or {}
        overrides = {str(k): str(v) for k, v in (raw.get("severity_overrides") or {}).items()}
        scene_interactions = _parse_interactions(raw.get("interactions"), conv, scale)
        scene_dialogue = _parse_dialogue(raw.get("dialogue"), render.fps)

        scene = SceneIR(
            scene_id=scene_id,
            actors=actors,
            hulls=hulls,
            shots=shots,
            relations=relations,
            axis_subjects=axis_subjects,
            frame_source={"up": up, "handedness": handed, "units": units},
            drift_tags=tags,
            provenance=prov,
            lighting=lighting,
            disocclusion=DisocclusionPolicy(disocc),
            license={str(k): str(v) for k, v in lic.items()} if isinstance(lic, dict) else {},
            severity_overrides=overrides,
            render=render,
            config=config,
            interactions=scene_interactions,
            dialogue=scene_dialogue,
        )
        if render.size_configured:
            for shot in scene.shots:
                shot.camera.aspect = render.width / render.height
        return scene

    def _parse_actors(self, items: list[Any], conv: Callable, conv_dir: Callable, scale: float) -> list[Actor]:
        actors: list[Actor] = []
        for item in items:
            if not isinstance(item, dict) or "id" not in item:
                raise Scene2RenderError("each actor needs an id")
            aid = str(item["id"])
            hull_raw = item.get("hull") if isinstance(item.get("hull"), dict) else item
            pos = conv(hull_raw.get("position", item.get("position", [0, 0, 0])), f"actor {aid} position")
            shape = str(hull_raw.get("shape", "capsule"))
            height = float(hull_raw.get("height", 1.7)) * scale
            radius = float(hull_raw.get("radius", 0.25)) * scale
            size_src = hull_raw.get("size", [radius * 2, height, radius * 2])
            size = tuple(float(c) * scale for c in vec3(size_src, "size"))
            hull = Hull(
                id=aid,
                shape=shape,
                transform=Transform(position=pos),
                size=size,  # type: ignore[arg-type]
                radius=radius,
                height=height,
                static=False,
                kind="actor",
                color_rgb=_opt_rgb(item.get("color_rgb"), f"actor {aid} color_rgb"),
            )
            limits = item.get("gaze_limits_deg") or {}
            facing = conv_dir(item["facing"], "facing") if "facing" in item else (0.0, 0.0, -1.0)
            actors.append(
                Actor(
                    id=aid,
                    hull=hull,
                    facing=facing,
                    look_at=str(item["look_at"]) if item.get("look_at") else None,
                    gaze_yaw_limit_deg=float(limits.get("yaw", 70.0)),
                    gaze_pitch_limit_deg=float(limits.get("pitch", 40.0)),
                    appearance_bank=item.get("appearance_bank"),
                    appearance=_parse_appearance(item.get("appearance"), aid),
                )
            )
        return actors

    def _parse_hulls(self, items: list[Any], conv: Callable, scale: float) -> list[Hull]:
        hulls: list[Hull] = []
        for item in items:
            hid = str(item.get("id"))
            pos = conv(item.get("position", [0, 0, 0]), f"hull {hid} position")
            size = tuple(float(c) * scale for c in vec3(item.get("size", [1, 1, 1]), "size"))
            hulls.append(
                Hull(
                    id=hid,
                    shape=str(item.get("shape", "box")),
                    transform=Transform(position=pos),
                    size=size,  # type: ignore[arg-type]
                    radius=float(item.get("radius", 0.5)) * scale,
                    height=float(item.get("height", size[1])) * scale,
                    static=bool(item.get("static", True)),
                    kind=str(item.get("kind", "prop")),
                    color_rgb=_opt_rgb(item.get("color_rgb"), f"hull {hid} color_rgb"),
                )
            )
        return hulls

    def _parse_shots(self, items: list[Any], conv: Callable, scale: float, fps: float) -> list[Shot]:
        shots: list[Shot] = []
        for item in items:
            cam = item.get("camera") or {}
            if "position" not in cam or "look_at" not in cam:
                raise Scene2RenderError(f"shot {item.get('id')} camera needs position and look_at")
            shot_id = str(item.get("id", f"shot_{len(shots) + 1}"))
            _require_path_id(shot_id, "shot id")
            camera = Camera(
                position=conv(cam["position"], "camera position"),
                look_at=conv(cam["look_at"], "camera look_at"),
                fov_y_deg=float(cam.get("fov_y_deg", 40.0)),
                aspect=float(cam.get("aspect", 16.0 / 9.0)),
                near=float(cam.get("near", 0.05)) * scale,
                far=float(cam.get("far", 1000.0)) * scale,
                projection=str(cam.get("projection", "pinhole")),
                roll_deg=float(cam.get("roll_deg", 0.0)),
                optics=_parse_optics(cam, shot_id, scale),
            )
            shots.append(
                Shot(
                    id=shot_id,
                    camera=camera,
                    subjects=[str(s) for s in item.get("subjects", [])],
                    duration_s=float(item.get("duration_s", 1.0)),
                    cut=str(item.get("cut", "hard")),
                    keyframes=_parse_keyframes(item, shot_id, conv, scale),
                    interactions=_parse_interactions(item.get("interactions"), conv, scale, shot_id=shot_id),
                    dialogue=_parse_dialogue(item.get("dialogue"), fps, shot_id=shot_id),
                )
            )
        return shots

"""FrameNormalizer: upstream axes, handedness, and units to the canonical frame."""

from __future__ import annotations

from typing import Any

from scene2render.errors import Scene2RenderError
from scene2render.interfaces import FrameNormalizer
from scene2render.render_settings import resolve_render
from scene2render.ir.models import (
    Actor,
    Camera,
    DisocclusionPolicy,
    Hull,
    Keyframe,
    LightingProvenance,
    Optics,
    Provenance,
    Relation,
    SceneIR,
    Shot,
    Transform,
    vec3,
)

UNIT_TO_METERS = {"meters": 1.0, "centimeters": 0.01, "millimeters": 0.001, "feet": 0.3048}


class DefaultFrameNormalizer(FrameNormalizer):
    def normalize(self, raw: dict[str, Any]) -> SceneIR:
        version = str(raw.get("schema_version", "0.1"))
        if version not in {"0.1", "0.0"}:
            raise Scene2RenderError(f"unsupported schema_version {version}")
        scene_id = raw.get("scene_id") or raw.get("id")
        if not isinstance(scene_id, str) or not scene_id:
            raise Scene2RenderError("scene_id is required")

        frame = raw.get("frame") or {}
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
        if tags:
            prov.append(Provenance("frame", "computed", 1.0, ", ".join(tags)))
        else:
            prov.append(Provenance("frame", "measured", 1.0, "already canonical"))

        def conv(v: Any, what: str) -> tuple[float, float, float]:
            x, y, z = vec3(v, what)
            if up == "z_up":
                # Rotate -90 degrees about X: source Z becomes Y.
                x, y, z = x, z, -y
            if handed == "left":
                x = -x
            return (x * scale, y * scale, z * scale)

        def conv_dir(v: Any, what: str) -> tuple[float, float, float]:
            x, y, z = vec3(v, what)
            if up == "z_up":
                x, y, z = x, z, -y
            if handed == "left":
                x = -x
            return (x, y, z)

        actors: list[Actor] = []
        for item in raw.get("actors") or []:
            if not isinstance(item, dict) or "id" not in item:
                raise Scene2RenderError("each actor needs an id")
            hull_raw = item.get("hull") if isinstance(item.get("hull"), dict) else item
            pos = conv(hull_raw.get("position", item.get("position", [0, 0, 0])), f"actor {item['id']} position")
            shape = str(hull_raw.get("shape", "capsule"))
            height = float(hull_raw.get("height", 1.7)) * scale
            radius = float(hull_raw.get("radius", 0.25)) * scale
            size_src = hull_raw.get("size", [radius * 2, height, radius * 2])
            size = tuple(float(c) * scale for c in vec3(size_src, "size"))
            hull = Hull(
                id=str(item["id"]),
                shape=shape,
                transform=Transform(position=pos),
                size=size,  # type: ignore[arg-type]
                radius=radius,
                height=height,
                static=False,
            )
            limits = item.get("gaze_limits_deg") or {}
            facing = conv_dir(item["facing"], "facing") if "facing" in item else (0.0, 0.0, -1.0)
            actors.append(
                Actor(
                    id=str(item["id"]),
                    hull=hull,
                    facing=facing,
                    look_at=str(item["look_at"]) if item.get("look_at") else None,
                    gaze_yaw_limit_deg=float(limits.get("yaw", 70.0)),
                    gaze_pitch_limit_deg=float(limits.get("pitch", 40.0)),
                    appearance_bank=item.get("appearance_bank"),
                )
            )

        hulls: list[Hull] = []
        for item in raw.get("hulls") or []:
            pos = conv(item.get("position", [0, 0, 0]), f"hull {item.get('id')} position")
            size = tuple(float(c) * scale for c in vec3(item.get("size", [1, 1, 1]), "size"))
            hulls.append(
                Hull(
                    id=str(item["id"]),
                    shape=str(item.get("shape", "box")),
                    transform=Transform(position=pos),
                    size=size,  # type: ignore[arg-type]
                    radius=float(item.get("radius", 0.5)) * scale,
                    height=float(item.get("height", size[1])) * scale,
                    static=bool(item.get("static", True)),
                )
            )

        def opt_float(value: Any, what: str) -> float | None:
            if value is None:
                return None
            try:
                return float(value)
            except (TypeError, ValueError) as exc:
                raise Scene2RenderError(f"{what} must be a number") from exc

        def parse_optics(cam: dict, shot_id: str) -> Optics | None:
            raw_opt = cam.get("optics")
            if raw_opt is None:
                return None
            if not isinstance(raw_opt, dict):
                raise Scene2RenderError(f"shot {shot_id} camera optics must be a mapping")
            focus = opt_float(raw_opt.get("focus_distance_m"), "focus_distance_m")
            optics = Optics(
                focal_length_mm=opt_float(raw_opt.get("focal_length_mm"), "focal_length_mm"),
                sensor_width_mm=opt_float(raw_opt.get("sensor_width_mm"), "sensor_width_mm"),
                focus_distance_m=None if focus is None else focus * scale,
                f_stop=opt_float(raw_opt.get("f_stop"), "f_stop"),
                lens_model=str(raw_opt["lens_model"]) if raw_opt.get("lens_model") is not None else None,
            )
            for key in ("focal_length_mm", "sensor_width_mm", "focus_distance_m", "f_stop"):
                value = getattr(optics, key)
                if value is not None and value <= 0:
                    raise Scene2RenderError(f"shot {shot_id} optics {key} must be positive")
            return optics

        def parse_keyframes(item: dict, shot_id: str) -> list[Keyframe]:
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
                offsets = {
                    str(sid): conv(off, f"shot {shot_id} subject offset {sid}") for sid, off in offsets_raw.items()
                }
                focus = opt_float(k.get("focus_distance"), "keyframe focus_distance")
                keys.append(
                    Keyframe(
                        frame=frame,
                        camera_pos=conv(k["camera_pos"], "keyframe camera_pos"),
                        look_at=conv(k["look_at"], "keyframe look_at"),
                        fov_deg=opt_float(k.get("fov_deg"), "keyframe fov_deg"),
                        focus_distance=None if focus is None else focus * scale,
                        f_stop=opt_float(k.get("f_stop"), "keyframe f_stop"),
                        subject_offsets=offsets,
                    )
                )
            frames = [k.frame for k in keys]
            if frames != sorted(frames) or len(set(frames)) != len(frames):
                raise Scene2RenderError(f"shot {shot_id} keyframes must have strictly increasing frames")
            return keys

        shots: list[Shot] = []
        for item in raw.get("shots") or []:
            cam = item.get("camera") or {}
            if "position" not in cam or "look_at" not in cam:
                raise Scene2RenderError(f"shot {item.get('id')} camera needs position and look_at")
            shot_id = str(item.get("id", f"shot_{len(shots) + 1}"))
            camera = Camera(
                position=conv(cam["position"], "camera position"),
                look_at=conv(cam["look_at"], "camera look_at"),
                fov_y_deg=float(cam.get("fov_y_deg", 40.0)),
                aspect=float(cam.get("aspect", 16.0 / 9.0)),
                near=float(cam.get("near", 0.05)) * scale,
                far=float(cam.get("far", 1000.0)) * scale,
                projection=str(cam.get("projection", "pinhole")),
                roll_deg=float(cam.get("roll_deg", 0.0)),
                optics=parse_optics(cam, shot_id),
            )
            shots.append(
                Shot(
                    id=shot_id,
                    camera=camera,
                    subjects=[str(s) for s in item.get("subjects", [])],
                    duration_s=float(item.get("duration_s", 1.0)),
                    cut=str(item.get("cut", "hard")),
                    keyframes=parse_keyframes(item, shot_id),
                )
            )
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
        render = resolve_render(raw.get("render"))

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
        )
        if render.size_configured:
            for shot in scene.shots:
                shot.camera.aspect = render.width / render.height
        return scene

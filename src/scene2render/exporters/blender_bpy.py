"""blender_bpy target: a signed bundle with a headless blender (cycles) render script."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from scene2render import __version__
from scene2render.emitters.default_pass import BG, DefaultPassEmitter, instance_color
from scene2render.errors import Scene2RenderError
from scene2render.exporters.bundle import DEV_KEY, DEV_KEY_ID, load_key, sha256_file, sign_manifest
from scene2render.exporters.parity import STATUSES, entry
from scene2render.gates.engine import GateReport
from scene2render.interfaces import TargetExporter
from scene2render.ir.identifiers import check_bundle_output
from scene2render.ir.models import Hull, SceneIR, Shot
from scene2render.ir.visibility import camera_basis
from scene2render.solvers.optics import has_thin_lens, resolve_optics

TARGET = "blender_bpy"
DEVICES = ("auto", "cpu", "cuda", "optix")
HEIGHT = 180
SENSOR_WIDTH_MM = 36.0
SAMPLES = 64
GAZE_COLOR = (80, 220, 255)
GAZE_MARKER_RADIUS = 0.04
GAZE_MARKER_DISTANCE = 0.6

RENDER_SCRIPT = Path(__file__).with_name("blender_render_scene.py")


def r6(x: float) -> float:
    v = round(float(x), 6)
    return 0.0 if v == 0 else v


def to_blender(v) -> list[float]:
    """Scene IR (right-handed, Y-up) to blender (right-handed, Z-up): (x, y, z) -> (x, -z, y)."""
    x, y, z = (float(c) for c in v)
    return [r6(x), r6(-z), r6(y)]


def hull_box(hull: Hull) -> tuple[list[float], list[float]]:
    lo, hi = hull.bounds()
    corners = [to_blender((x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    blo = [r6(min(c[i] for c in corners)) for i in range(3)]
    bhi = [r6(max(c[i] for c in corners)) for i in range(3)]
    return blo, bhi


def subject_entry(hull: Hull, kind: str, index: int) -> dict[str, Any]:
    lo, hi = hull_box(hull)
    dims = [r6(hi[i] - lo[i]) for i in range(3)]
    center = [r6((hi[i] + lo[i]) / 2.0) for i in range(3)]
    sx, sy, sz = hull.transform.scale
    out: dict[str, Any] = {
        "id": hull.id,
        "kind": kind,
        "shape": hull.shape,
        "index": index,
        "color": list(instance_color(hull.id)),
        "base_position": to_blender(hull.transform.position),
        "center": center,
        "bounds": {"min": lo, "max": hi},
        "dimensions": dims,
    }
    if hull.shape == "capsule":
        out["radius"] = r6(hull.radius * max(sx, sz))
        out["height"] = r6(hull.height * sy)
    else:
        out["radius"] = None
        out["height"] = None
    return out


def camera_entry(shot: Shot, width: int | None = None, height: int | None = None) -> dict[str, Any]:
    cam = shot.camera
    b = camera_basis(cam)
    right = to_blender(b.right)
    up = to_blender(b.up)
    back = [-c for c in to_blender(b.forward)]
    # blender camera looks down local -Z, local +Y up, local +X right.
    rot = [[r6(right[i]), r6(up[i]), r6(back[i])] for i in range(3)]
    aspect = float(cam.aspect)
    if width is None or height is None:
        height = HEIGHT
        width = int(round(HEIGHT * aspect))
    focal = (SENSOR_WIDTH_MM / 2.0) / (b.tan_x if b.tan_x > 0 else 1e-9)
    out = {
        "shot_id": shot.id,
        "location": to_blender(cam.position),
        "look_at": to_blender(cam.look_at),
        "rotation_matrix": rot,
        "forward": to_blender(b.forward),
        "up": up,
        "right": right,
        "fov_y_deg": r6(cam.fov_y_deg),
        "aspect": r6(aspect),
        "focal_length_mm": r6(focal),
        "sensor_fit": "HORIZONTAL",
        "sensor_width_mm": SENSOR_WIDTH_MM,
        "sensor_height_mm": r6(SENSOR_WIDTH_MM / aspect),
        "clip_start": r6(cam.near),
        "clip_end": r6(cam.far),
        "roll_deg": r6(cam.roll_deg),
        "projection": cam.projection,
        "resolution": {"width": width, "height": height},
    }
    if has_thin_lens(shot):
        params = resolve_optics(shot)
        if cam.optics is not None and cam.optics.focal_length_mm:
            out["focal_length_mm"] = r6(float(params["focal_length_mm"]))
        if cam.optics is not None and cam.optics.sensor_width_mm:
            out["sensor_width_mm"] = r6(float(params["sensor_width_mm"]))
            out["sensor_height_mm"] = r6(float(params["sensor_width_mm"]) / aspect)
        out["dof"] = {
            "use_dof": True,
            "focus_distance": r6(float(params["focus_distance_m"])),
            "aperture_fstop": r6(float(params["f_stop"])),
        }
        out["optics"] = {
            "focal_length_mm": r6(float(params["focal_length_mm"])),
            "sensor_width_mm": r6(float(params["sensor_width_mm"])),
            "focus_distance_m": r6(float(params["focus_distance_m"])),
            "f_stop": r6(float(params["f_stop"])),
            "lens_model": params["lens_model"],
        }
    return out


def lighting_rig() -> list[dict[str, Any]]:
    """fixed three-light sun rig in blender coordinates; the IR carries no light positions."""
    rig = [
        ("key", (-3.0, -4.0, 6.0), 3.0),
        ("fill", (4.0, -3.0, 3.0), 1.2),
        ("rim", (0.0, 4.0, 5.0), 2.0),
    ]
    out = []
    for name, loc, energy in rig:
        n = math.sqrt(sum(c * c for c in loc))
        out.append({
            "name": name,
            "type": "SUN",
            "location": [r6(c) for c in loc],
            "direction": [r6(-c / n) for c in loc],
            "energy": energy,
            "angle_deg": 5.0,
        })
    return out


def build_payload(scene: SceneIR, device: str) -> dict[str, Any]:
    out_w = int(scene.render.width)
    out_h = int(scene.render.height)
    fps = float(scene.render.fps)
    subjects = []
    index = 0
    for actor in scene.actors:
        index += 1
        subjects.append(subject_entry(actor.hull, "actor", index))
    for hull in scene.hulls:
        index += 1
        subjects.append(subject_entry(hull, "prop", index))
    markers = []
    for actor in scene.actors:
        d = actor.gaze if actor.gaze is not None else actor.facing
        eye = to_blender(actor.eye())
        dv = to_blender(d)
        n = math.sqrt(sum(c * c for c in dv)) or 1.0
        tip = [r6(eye[i] + dv[i] / n * GAZE_MARKER_DISTANCE) for i in range(3)]
        markers.append({
            "actor": actor.id,
            "eye": eye,
            "direction": [r6(c / n) for c in dv],
            "position": tip,
            "radius": GAZE_MARKER_RADIUS,
            "color": list(GAZE_COLOR),
            "source": "gaze" if actor.gaze is not None else "facing",
        })
    shots = []
    for order, shot in enumerate(scene.shots):
        cam = camera_entry(shot, out_w, out_h)
        shots.append({
            "order": order,
            "shot_id": shot.id,
            "subjects": list(shot.subjects),
            "duration_s": r6(shot.duration_s),
            "cut": shot.cut,
            "camera": cam,
            "resolution": cam["resolution"],
            "outputs": {"render": f"{shot.id}_render.png", "id": f"{shot.id}_id.png"},
        })
    return {
        "schema_version": "0.1",
        "target": TARGET,
        "scene_id": scene.scene_id,
        "coordinates": {
            "source": "Scene IR: right-handed, Y-up, meters",
            "target": "blender: right-handed, Z-up, meters",
            "mapping": "(x, y, z)_ir -> (x, -z, y)_blender",
            "units": "meters",
            "handedness": "right",
            "up_axis": "z",
            "camera": "blender camera looks down local -Z, local +Y up, local +X right; rotation_matrix columns are right, up, -forward",
            "hull_position": "base center",
        },
        "scene_config": scene.config.to_dict(),
        "actor_appearances": {a.id: a.appearance.to_dict() for a in scene.actors if not a.appearance.is_default},
        "interactions": [i.to_dict() for i in scene.all_interactions()],
        "dialogue": [d.to_dict() for d in scene.all_dialogue()],
        "timeline_markers": [
            {"frame": d.start_frame, "name": f"dialogue:{d.speaker}", "text": d.text, "shot_id": d.shot_id}
            for d in scene.all_dialogue()
        ] + [
            {"frame": i.start_frame, "name": f"interaction:{i.kind}:{i.prop_id}", "shot_id": i.shot_id}
            for i in scene.all_interactions()
        ],
        "render": {
            "engine": "CYCLES",
            "device": device,
            "device_order": {"auto": ["OPTIX", "CUDA", "CPU"], "optix": ["OPTIX", "CUDA", "CPU"], "cuda": ["CUDA", "CPU"], "cpu": ["CPU"]}[device],
            "fallback": "CPU",
            "seed": 0,
            "samples": SAMPLES,
            "adaptive_sampling": False,
            "denoising": False,
            "view_transform": "Standard",
            "fps": int(fps) if fps.is_integer() else fps,
            "resolution": {"width": out_w, "height": out_h},
        },
        "background": {"lit_rgb": [40, 40, 46], "id_rgb": list(BG)},
        "subjects": subjects,
        "gaze_markers": markers,
        "lights": lighting_rig(),
        "shots": shots,
    }


def blender_parity(scene: SceneIR, device: str) -> dict:
    if device == "cpu":
        gpu = entry("gpu_cycles_acceleration", "dropped", "downgraded", 0.0, "device cpu requested; cycles renders on CPU")
    else:
        gpu = entry(
            "gpu_cycles_acceleration",
            "approximated",
            "estimated",
            0.5,
            f"device {device}: the script uses OptiX or CUDA when blender reports one, otherwise falls back to CPU",
        )
    entries = [
        entry("camera_extrinsics", "exact", "computed", 1.0, "camera location and rotation converted to blender Z-up"),
        entry("lens_focal_length", "exact", "computed", 1.0, "focal length from vertical field of view and sensor width"),
        entry("subject_placement", "exact", "computed", 1.0, "hull base, center, and bounds converted to blender Z-up"),
        gpu,
        entry("rig_skeleton_skinning", "approximated", "downgraded", 0.5, "actors are capsule or box proxy hulls, not skinned rigs"),
        entry("interactive_timeline_slots", "dropped", "downgraded", 0.0, "one still per shot; no editable timeline"),
    ]
    if not {s.camera.projection for s in scene.shots} <= {"pinhole"}:
        entries.append(entry("lens_optics", "dropped", "downgraded", 0.0, "non-linear projection is rendered as perspective"))
    elif any(has_thin_lens(s) for s in scene.shots):
        entries.append(
            entry(
                "lens_optics",
                "exact",
                "computed",
                1.0,
                "thin-lens depth of field: focus distance and f-stop written to the blender camera",
            )
        )
    summary = {s: sum(1 for e in entries if e["status"] == s) for s in STATUSES}
    return {"schema_version": "0.1", "target": TARGET, "entries": entries, "summary": summary}


class BlenderBpyExporter(TargetExporter):
    target = TARGET

    def __init__(self, device: str = "auto", emitter: DefaultPassEmitter | None = None) -> None:
        if device not in DEVICES:
            raise Scene2RenderError(f"unknown blender_bpy device: {device} (choose auto, cpu, cuda, optix)")
        self.device = device
        self.emitter = emitter or DefaultPassEmitter()
        self.compute_fallback: str | None = None

    def capabilities(self) -> dict[str, str]:
        return {e["capability"]: e["status"] for e in blender_parity(SceneIR(scene_id="capabilities"), self.device)["entries"]}

    def export(self, scene: SceneIR, report: GateReport, out_dir: Path, **options: Any) -> Path:
        t0 = time.perf_counter()
        device = str(options.get("device") or self.device)
        if device not in DEVICES:
            raise Scene2RenderError(f"unknown blender_bpy device: {device} (choose auto, cpu, cuda, optix)")
        out_dir = Path(out_dir)
        check_bundle_output(scene, out_dir, TARGET)
        bundle = out_dir / f"{scene.scene_id}.{TARGET}.bundle"
        bdir = bundle / "blender"
        renders = bundle / "renders"
        telemetry = bundle / "telemetry"
        for d in (bdir, renders, telemetry):
            d.mkdir(parents=True, exist_ok=True)

        backend = options.get("backend")
        compute_device = backend.device() if backend is not None else "cpu"
        parity = blender_parity(scene, device)
        dropped = int(parity["summary"]["dropped"])
        report.parity_dropped = dropped
        quarantined = report.quarantined

        payload = build_payload(scene, device)
        (bdir / "scene_payload.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (bdir / "render_scene.py").write_bytes(RENDER_SCRIPT.read_bytes())

        t_raster = time.perf_counter()
        for shot in scene.shots:
            passes = self.emitter.render_shot(scene, shot)
            passes["id"].save(renders / f"{shot.id}_id.png", format="PNG")
            passes["overlay"].save(renders / f"{shot.id}_render.png", format="PNG")
        raster_ms = (time.perf_counter() - t_raster) * 1000.0

        (bundle / "ir.scene.json").write_text(json.dumps(scene.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (bundle / "parity_report.json").write_text(json.dumps(parity, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        lines = [json.dumps(f.to_dict(), sort_keys=True) for f in report.findings]
        if not lines:
            lines = [json.dumps({"gate": "engine", "code": "pass", "severity": "allow_override"}, sort_keys=True)]
        (telemetry / "gate_log.ndjson").write_text("\n".join(lines) + "\n", encoding="utf-8")

        files = []
        for path in sorted(p for p in bundle.rglob("*") if p.is_file() and p.name != "manifest.json"):
            rel = path.relative_to(bundle).as_posix()
            files.append({"path": rel, "sha256": sha256_file(path), "size_bytes": path.stat().st_size})

        lic = dict(scene.license)
        for key, opt in (("id", "license_id"), ("attribution", "attribution"), ("usage_terms", "usage_terms")):
            if options.get(opt):
                lic[key] = str(options[opt])
        lic.setdefault("id", "LicenseRef-unspecified")

        manifest = {
            "schema_version": "0.1",
            "bundle_id": f"{scene.scene_id}.{TARGET}",
            "scene_id": scene.scene_id,
            "target": TARGET,
            "generator": f"scene2render {__version__}",
            "compute_device": compute_device,
            "quarantined": quarantined,
            "files": files,
            "stat_block": {
                "compute_device": compute_device,
                "compute_fallback": self.compute_fallback,
                "shot_count": len(scene.shots),
                "frame_count": len(scene.shots),
                "gate_errors": len(report.errors),
                "gate_warnings": len(report.warnings),
                "parity_dropped": dropped,
                "prep_ms": 0.0,
                "raster_ms": round(raster_ms, 3),
                "export_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            },
            "license": {
                "id": lic.get("id", "LicenseRef-unspecified"),
                "attribution": lic.get("attribution", ""),
                "usage_terms": lic.get("usage_terms", ""),
            },
        }
        key_info = load_key(options.get("signing_key"))
        key, key_id = (DEV_KEY, DEV_KEY_ID) if key_info is None else key_info
        manifest["signatures"] = [{"alg": "hmac-sha256", "key_id": key_id, "value": sign_manifest(manifest, key)}]
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return bundle

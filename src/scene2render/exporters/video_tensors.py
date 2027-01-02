"""video_tensors target: deterministic control tensors for video models."""

from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from scene2render import __version__
from scene2render.emitters.default_pass import BG, DefaultPassEmitter, _hit_aabb, _normal_at, _rays, instance_color
from scene2render.exporters.bundle import DEV_KEY, DEV_KEY_ID, load_key, sha256_file, sign_manifest
from scene2render.exporters.parity import STATUSES, entry
from scene2render.gates.engine import GateReport
from scene2render.interfaces import TargetExporter
from scene2render.ir.identifiers import check_bundle_output
from scene2render.ir.models import SceneIR, Shot
from scene2render.ir.visibility import camera_basis, project, visible_face_side
from scene2render.solvers.disocclusion import DepthIdDisocclusionSolver
from scene2render.solvers.motion import shot_at_sample
from scene2render.solvers.optics import has_thin_lens, resolve_optics, shot_coc_map

TARGET = "video_tensors"
WIDTH = 320
HEIGHT = 180
FRAME_RATE = 24


def save_npz_deterministic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write an .npz whose bytes do not depend on the clock (fixed zip timestamps)."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(filename=f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, buf.getvalue())


def view_matrix(shot: Shot) -> np.ndarray:
    """world-to-camera 4x4: camera looks down -Z, +X right, +Y up."""
    b = camera_basis(shot.camera)
    rot = np.array([b.right, b.up, tuple(-c for c in b.forward)], dtype=np.float64)
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = -rot @ np.array(b.position, dtype=np.float64)
    return m.astype(np.float32)


def render_controls(scene: SceneIR, shot: Shot, width: int = WIDTH, height: int = HEIGHT) -> dict[str, np.ndarray]:
    """raw control arrays for one shot, from the same ray cast as the default pass."""
    _, origin, dirs = _rays(shot, width, height)
    hulls = scene.all_hulls()
    best_t = np.full((height, width), np.inf)
    best_i = np.full((height, width), -1, dtype=int)
    for i, hull in enumerate(hulls):
        lo, hi = hull.bounds()
        hit, t = _hit_aabb(origin, dirs, lo, hi)
        closer = hit & (t < best_t)
        best_t = np.where(closer, t, best_t)
        best_i = np.where(closer, i, best_i)
    hit_any = best_i >= 0

    depth = np.zeros((height, width), dtype=np.float32)
    if hit_any.any():
        finite = best_t[hit_any]
        dmin, dmax = float(finite.min()), float(finite.max())
        span = max(dmax - dmin, 1e-6)
        depth[hit_any] = (1.0 - (best_t[hit_any] - dmin) / span).astype(np.float32)
    depth = np.clip(depth, 0.0, 1.0).astype(np.float32)

    normal = np.zeros((height, width, 3), dtype=np.float32)
    id_mask = np.zeros((height, width), dtype=np.uint8)
    id_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    id_rgb[:] = BG
    points = origin + dirs * np.where(hit_any, best_t, 0.0)[..., None]
    for i, hull in enumerate(hulls):
        mask = best_i == i
        if not mask.any():
            continue
        lo, hi = hull.bounds()
        n = _normal_at(points, lo, hi)
        normal[mask] = n[mask].astype(np.float32)
        id_mask[mask] = np.uint8(min(i + 1, 255))
        id_rgb[mask] = instance_color(hull.id)
    normal = np.clip(normal, -1.0, 1.0).astype(np.float32)

    rays = []
    for actor in scene.actors:
        eye = actor.eye()
        d = actor.gaze if actor.gaze is not None else actor.facing
        rays.append([eye[0], eye[1], eye[2], d[0], d[1], d[2]])
    gaze = np.array(rays, dtype=np.float32).reshape(-1, 6)
    return {
        "depth": depth,
        "normal": normal,
        "id_mask": id_mask,
        "id_rgb": id_rgb,
        "camera_matrix": view_matrix(shot),
        "gaze_rays": gaze,
    }


def _depth_png(depth: np.ndarray) -> Image.Image:
    return Image.fromarray(np.round(depth * 255.0).astype(np.uint8), "L")


def _normal_png(normal: np.ndarray, hit: np.ndarray) -> Image.Image:
    enc = np.clip((normal * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    enc[~hit] = (128, 128, 255)
    return Image.fromarray(enc, "RGB")


def shot_references(scene: SceneIR, shot: Shot) -> dict[str, Any]:
    basis = camera_basis(shot.camera)
    faces = {}
    positions = {}
    for actor in scene.actors:
        faces[actor.id] = visible_face_side(actor.facing, actor.hull.transform.position, shot.camera.position)
        p = project(basis, actor.hull.center())
        positions[actor.id] = None if p is None else [round(float(p[0]), 6), round(float(p[1]), 6)]
    return {
        "visible_face_side": faces,
        "screen_positions": positions,
        "subjects": list(shot.subjects),
        "duration_s": shot.duration_s,
    }


def video_tensors_parity(scene: SceneIR) -> dict:
    entries = [
        entry("depth_map", "exact", "computed", 1.0, "per-pixel ray-cast depth, normalized per shot"),
        entry("surface_normals", "exact", "computed", 1.0, "axis-aligned hull face normals in world space"),
        entry("id_silhouette_mask", "exact", "computed", 1.0, "instance index per pixel; 0 is background"),
        entry("camera_extrinsics", "exact", "computed", 1.0, "world-to-camera 4x4 view matrix"),
        entry("gaze_rays", "exact", "computed", 1.0, "eye origin and solved gaze direction per actor"),
        entry(
            "rig_skeleton_skinning",
            "dropped",
            "downgraded",
            0.0,
            "control tensors carry hull proxies, not live skeletal rigs",
        ),
        entry(
            "interactive_timeline_slots",
            "dropped",
            "downgraded",
            0.0,
            "one still per shot; no editable timeline",
        ),
    ]
    if not {s.camera.projection for s in scene.shots} <= {"pinhole"}:
        entries.append(entry("lens_optics", "dropped", "downgraded", 0.0, "non-linear projection is ray-cast as pinhole"))
    elif any(has_thin_lens(s) for s in scene.shots):
        entries.append(entry("lens_optics", "exact", "computed", 1.0, "thin-lens circle-of-confusion map from metric depth"))
    if any(s.has_motion for s in scene.shots):
        entries.append(
            entry(
                "disocclusion",
                "exact",
                "computed",
                1.0,
                "screen-space disocclusion and occlusion masks between consecutive sampled frames",
            )
        )
    summary = {s: sum(1 for e in entries if e["status"] == s) for s in STATUSES}
    return {"schema_version": "0.1", "target": TARGET, "entries": entries, "summary": summary}


class VideoTensorsExporter(TargetExporter):
    target = TARGET

    def __init__(self, emitter: DefaultPassEmitter | None = None, width: int = WIDTH, height: int = HEIGHT) -> None:
        self.emitter = emitter
        self.width = width
        self.height = height
        self.compute_fallback: str | None = None

    def capabilities(self) -> dict[str, str]:
        return {e["capability"]: e["status"] for e in video_tensors_parity(_empty_scene())["entries"]}

    def export(self, scene: SceneIR, report: GateReport, out_dir: Path, **options: Any) -> Path:
        t0 = time.perf_counter()
        out_dir = Path(out_dir)
        check_bundle_output(scene, out_dir, TARGET)
        bundle = out_dir / f"{scene.scene_id}.{TARGET}.bundle"
        tensors = bundle / "tensors"
        renders = bundle / "renders"
        telemetry = bundle / "telemetry"
        for d in (tensors, renders, telemetry):
            d.mkdir(parents=True, exist_ok=True)

        backend = options.get("backend")
        device = backend.device() if backend is not None else "cpu"
        parity = video_tensors_parity(scene)
        dropped = int(parity["summary"]["dropped"])
        report.parity_dropped = dropped
        quarantined = report.quarantined

        self.width = int(scene.render.width)
        self.height = int(scene.render.height)
        fps = float(scene.render.fps)

        arrays: dict[str, np.ndarray] = {}
        shots_meta = []
        t_raster = time.perf_counter()
        tiles: list[Image.Image] = []
        for order, shot in enumerate(scene.shots):
            c = render_controls(scene, shot, self.width, self.height)
            for key in ("depth", "normal", "id_mask", "camera_matrix", "gaze_rays"):
                arrays[f"{shot.id}/{key}"] = c[key]
            hit = c["id_mask"] > 0
            depth_img = _depth_png(c["depth"])
            normal_img = _normal_png(c["normal"], hit)
            id_img = Image.fromarray(c["id_rgb"], "RGB")
            depth_img.save(renders / f"{shot.id}_depth.png", format="PNG")
            normal_img.save(renders / f"{shot.id}_normal.png", format="PNG")
            id_img.save(renders / f"{shot.id}_id.png", format="PNG")
            strip = Image.new("RGB", (self.width * 3, self.height), (8, 8, 10))
            strip.paste(depth_img.convert("RGB"), (0, 0))
            strip.paste(normal_img, (self.width, 0))
            strip.paste(id_img, (self.width * 2, 0))
            strip.save(renders / f"{shot.id}_contact_sheet.png", format="PNG")
            tiles.append(id_img)
            keys = ["depth", "normal", "id_mask", "camera_matrix", "gaze_rays"]
            motion_meta = None
            if shot.has_motion:
                solved = DepthIdDisocclusionSolver().solve_shot(scene, shot, self.width, self.height)
                arrays[f"{shot.id}/disocclusion_mask"] = solved["disocclusion_mask"]
                arrays[f"{shot.id}/occlusion_mask"] = solved["occlusion_mask"]
                last = solved["last_sample"]
                posed_scene, posed_shot = shot_at_sample(scene, shot, last)
                coc = shot_coc_map(
                    posed_scene, posed_shot, self.width, self.height, last.focus_distance, last.f_stop
                )
                arrays[f"{shot.id}/coc_map"] = coc
                keys += ["disocclusion_mask", "occlusion_mask", "coc_map"]
                Image.fromarray(solved["disocclusion_mask"], "L").save(
                    renders / f"{shot.id}_disocclusion.png", format="PNG"
                )
                Image.fromarray(solved["occlusion_mask"], "L").save(
                    renders / f"{shot.id}_occlusion.png", format="PNG"
                )
                coc_max = float(coc.max()) if coc.size else 0.0
                coc_img = np.round(coc / coc_max * 255.0).astype(np.uint8) if coc_max > 0 else np.zeros_like(coc, dtype=np.uint8)
                Image.fromarray(coc_img, "L").save(renders / f"{shot.id}_coc.png", format="PNG")
                params = resolve_optics(shot, last.focus_distance, last.f_stop)
                motion_meta = {
                    "frames": solved["frames"],
                    "disocclusion": solved["stats"],
                    "coc_frame": last.frame,
                    "coc_max_px": round(coc_max, 6),
                    "optics": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in params.items()},
                }
            ref = shot_references(scene, shot)
            meta = {
                "order": order,
                "shot_id": shot.id,
                "keys": {k: f"{shot.id}/{k}" for k in keys},
                "foreground_pixels": int(hit.sum()),
                **ref,
            }
            if motion_meta is not None:
                meta["motion"] = motion_meta
            shots_meta.append(meta)
        sheet = Image.new("RGB", (self.width * max(len(tiles), 1), self.height), (8, 8, 10))
        for i, tile in enumerate(tiles):
            sheet.paste(tile, (i * self.width, 0))
        sheet.save(renders / "contact_sheet.png", format="PNG")
        raster_ms = (time.perf_counter() - t_raster) * 1000.0

        save_npz_deterministic(tensors / "control_pack.npz", arrays)
        hulls = scene.all_hulls()
        manifest_t = {
            "schema_version": "0.1",
            "target": TARGET,
            "scene_id": scene.scene_id,
            "resolution": {"width": self.width, "height": self.height},
            "frame_rate": int(fps) if fps.is_integer() else fps,
            "fps": int(fps) if fps.is_integer() else fps,
            "samples_per_shot": 1,
            "shot_order": [s.id for s in scene.shots],
            "coordinate_convention": {
                "world": "right-handed, Y-up, meters",
                "camera": "world-to-camera view matrix; camera looks down -Z, +X right, +Y up",
                "image": "x right, y down; row 0 is the top",
                "normals": "world space, unit length on hits, zero on background",
                "depth": "1.0 nearest hit, 0.0 background; normalized per shot",
                "gaze_rays": "[origin_x, origin_y, origin_z, dir_x, dir_y, dir_z] in world space",
            },
            "arrays": {
                "depth": {"shape": [self.height, self.width], "dtype": "float32", "range": [0.0, 1.0]},
                "normal": {"shape": [self.height, self.width, 3], "dtype": "float32", "range": [-1.0, 1.0]},
                "id_mask": {"shape": [self.height, self.width], "dtype": "uint8", "range": [0, len(hulls)]},
                "camera_matrix": {"shape": [4, 4], "dtype": "float32"},
                "gaze_rays": {"shape": [len(scene.actors), 6], "dtype": "float32"},
            },
            "instances": [{"index": i + 1, "id": h.id, "color": list(instance_color(h.id))} for i, h in enumerate(hulls)],
            "background": {"id_mask": 0, "preview_rgb": list(BG)},
            "scene_config": scene.config.to_dict(),
            "actors": [a.to_dict() for a in scene.actors],
            "interactions": [i.to_dict() for i in scene.all_interactions()],
            "dialogue": [d.to_dict() for d in scene.all_dialogue()],
            "intended_for": ["depth, normal, and segmentation control branches of video models"],
            "shots": shots_meta,
        }
        (tensors / "tensor_manifest.json").write_text(json.dumps(manifest_t, indent=2, sort_keys=True) + "\n", encoding="utf-8")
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
            "compute_device": device,
            "quarantined": quarantined,
            "files": files,
            "stat_block": {
                "compute_device": device,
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


def _empty_scene() -> SceneIR:
    return SceneIR(scene_id="capabilities")

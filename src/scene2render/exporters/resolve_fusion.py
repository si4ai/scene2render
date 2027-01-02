"""resolve_fusion target: a signed bundle with one davinci resolve / fusion .comp per shot."""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from scene2render import __version__
from scene2render.emitters.default_pass import DefaultPassEmitter
from scene2render.exporters.bundle import DEV_KEY, DEV_KEY_ID, load_key, sha256_file, sign_manifest
from scene2render.exporters.parity import STATUSES, entry
from scene2render.exporters.video_tensors import _depth_png, _normal_png, render_controls, shot_references
from scene2render.gates.engine import GateReport
from scene2render.interfaces import TargetExporter
from scene2render.ir.identifiers import check_bundle_output
from scene2render.ir.models import Hull, SceneIR, Shot
from scene2render.ir.visibility import camera_basis

TARGET = "resolve_fusion"
WIDTH = 320
HEIGHT = 180
FRAME_RATE = 24
APERTURE_WIDTH_IN = 36.0 / 25.4  # 36 mm horizontal film back, in inches (fusion aperture unit)
ROTATION_ORDER = "YXZ"  # fusion default: R = Ry * Rx * Rz
SHAPES = {"capsule": "SurfaceCylinderInputs", "box": "SurfaceCubeInputs"}


def r6(x: float) -> float:
    v = round(float(x), 6)
    return 0.0 if v == 0 else v


def fmt(x: float) -> str:
    """deterministic lua number literal."""
    v = r6(x)
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return repr(v)


def lua_string(s: str) -> str:
    return '"' + s.replace('\\', '\\\\').replace('"', '\\"') + '"'


def node_name(prefix: str, ident: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_]", "_", ident)
    return f"{prefix}_{safe}"


def frame_count(shot: Shot, fps: float = FRAME_RATE) -> int:
    return max(1, int(round(float(shot.duration_s) * float(fps))))


def camera_rotation_deg(shot: Shot) -> list[float]:
    """euler angles [x, y, z] in degrees for order YXZ (R = Ry * Rx * Rz).

    The camera matrix columns are the camera right, up, and back axes, so the
    default fusion camera (looking down -Z, +Y up) maps onto the shot camera.
    """
    b = camera_basis(shot.camera)
    back = [-c for c in b.forward]
    m = np.array([b.right, b.up, back], dtype=np.float64).T
    x = math.asin(max(-1.0, min(1.0, -float(m[1, 2]))))
    if abs(math.cos(x)) > 1e-9:
        y = math.atan2(float(m[0, 2]), float(m[2, 2]))
        z = math.atan2(float(m[1, 0]), float(m[1, 1]))
    else:  # looking straight up or down: fold roll into yaw
        y = math.atan2(-float(m[2, 0]), float(m[0, 0]))
        z = 0.0
    return [r6(math.degrees(x)), r6(math.degrees(y)), r6(math.degrees(z))]


def camera_entry(shot: Shot, width: int | None = None, height: int | None = None) -> dict[str, Any]:
    cam = shot.camera
    b = camera_basis(cam)
    aspect = float(cam.aspect)
    if width is None or height is None:
        height = HEIGHT
        width = int(round(HEIGHT * aspect))
    tan_x = b.tan_x if b.tan_x > 0 else 1e-9
    focal = (36.0 / 2.0) / tan_x
    return {
        "node": "Camera3D1",
        "position": [r6(c) for c in cam.position],
        "look_at": [r6(c) for c in cam.look_at],
        "rotation_deg": camera_rotation_deg(shot),
        "rotation_order": ROTATION_ORDER,
        "forward": [r6(c) for c in b.forward],
        "up": [r6(c) for c in b.up],
        "right": [r6(c) for c in b.right],
        "fov_y_deg": r6(cam.fov_y_deg),
        "fov_x_deg": r6(math.degrees(2.0 * math.atan(tan_x))),
        "aspect": r6(aspect),
        "focal_length_mm": r6(focal),
        "aperture_w_in": r6(APERTURE_WIDTH_IN),
        "aperture_h_in": r6(APERTURE_WIDTH_IN / aspect),
        "near": r6(cam.near),
        "far": r6(cam.far),
        "roll_deg": r6(cam.roll_deg),
        "projection": cam.projection,
        "resolution": {"width": width, "height": height},
    }


def subject_entry(hull: Hull, kind: str, index: int) -> dict[str, Any]:
    lo, hi = hull.bounds()
    sx, sy, sz = hull.transform.scale
    out: dict[str, Any] = {
        "id": hull.id,
        "kind": kind,
        "index": index,
        "shape": hull.shape,
        "fusion_shape": SHAPES.get(hull.shape, "SurfaceCubeInputs"),
        "node": node_name("Shape3D", hull.id),
        "base_position": [r6(c) for c in hull.transform.position],
        "center": [r6((lo[i] + hi[i]) / 2.0) for i in range(3)],
        "bounds": {"min": [r6(c) for c in lo], "max": [r6(c) for c in hi]},
        "dimensions": [r6(hi[i] - lo[i]) for i in range(3)],
    }
    if hull.shape == "capsule":
        out["radius"] = r6(hull.radius * max(sx, sz))
        out["height"] = r6(hull.height * sy)
    return out


def scene_subjects(scene: SceneIR) -> list[dict[str, Any]]:
    out = [subject_entry(a.hull, "actor", i) for i, a in enumerate(scene.actors)]
    n = len(out)
    out += [subject_entry(h, "prop", n + i) for i, h in enumerate(scene.hulls)]
    return out


# ---------------------------------------------------------------- .comp writer


class _Tool:
    def __init__(self, name: str, kind: str) -> None:
        self.name = name
        self.kind = kind
        self.inputs: list[tuple[str, str]] = []  # (input id, rendered value body)
        self.extra: list[str] = []

    def value(self, key: str, literal: str) -> None:
        self.inputs.append((key, f"Value = {literal},"))

    def number(self, key: str, x: float) -> None:
        self.value(key, fmt(x))

    def link(self, key: str, source: str, output: str = "Output") -> None:
        self.inputs.append((key, f"SourceOp = {lua_string(source)},\nSource = {lua_string(output)},"))


def _key(key: str) -> str:
    return key if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) else f"[{lua_string(key)}]"


def _render_tool(tool: _Tool, pos: tuple[float, float]) -> list[str]:
    lines = [f"\t\t{tool.name} = {tool.kind} {{"]
    lines += [f"\t\t\t{e}" for e in tool.extra]
    if tool.inputs:
        lines.append("\t\t\tInputs = {")
        for key, body in tool.inputs:
            parts = body.split("\n")
            lines.append(f"\t\t\t\t{_key(key)} = Input {{")
            lines += [f"\t\t\t\t\t{p}" for p in parts]
            lines.append("\t\t\t\t},")
        lines.append("\t\t\t},")
    lines.append(f"\t\t\tViewInfo = OperatorInfo {{ Pos = {{ {fmt(pos[0])}, {fmt(pos[1])} }} }},")
    lines.append("\t\t},")
    return lines


def _translate(tool: _Tool, p: list[float]) -> None:
    for axis, v in zip("XYZ", p):
        if v != 0:
            tool.number(f"Transform3DOp.Translate.{axis}", v)


def build_graph(scene: SceneIR, shot: Shot) -> tuple[list[_Tool], dict[str, Any]]:
    """tools for one shot, plus the manifest record of nodes and connections."""
    cam = camera_entry(shot, int(scene.render.width), int(scene.render.height))
    subjects = scene_subjects(scene)
    width = cam["resolution"]["width"]
    last = frame_count(shot, scene.render.fps) - 1
    tools: list[_Tool] = []
    links: list[dict[str, str]] = []

    camera = _Tool("Camera3D1", "Camera3D")
    _translate(camera, cam["position"])
    for axis, v in zip("XYZ", cam["rotation_deg"]):
        if v != 0:
            camera.number(f"Transform3DOp.Rotate.{axis}", v)
    camera.value("Transform3DOp.Rotate.RotOrder", f"FuID {{ {lua_string(ROTATION_ORDER)} }}")
    camera.number("AoV", cam["fov_x_deg"])
    camera.number("FLength", cam["focal_length_mm"])
    camera.value("FilmGate", f"FuID {{ {lua_string('User')} }}")
    camera.number("ApertureW", cam["aperture_w_in"])
    camera.number("ApertureH", cam["aperture_h_in"])
    camera.number("NearClip", cam["near"])
    camera.number("FarClip", cam["far"])
    tools.append(camera)

    for sub in subjects:
        shape = _Tool(sub["node"], "Shape3D")
        shape.value("Shape", f"FuID {{ {lua_string(sub['fusion_shape'])} }}")
        _translate(shape, sub["center"])
        dims = sub["dimensions"]
        if sub["fusion_shape"] == "SurfaceCylinderInputs":
            shape.number("SurfaceCylinderInputs.Radius", sub["radius"])
            shape.number("SurfaceCylinderInputs.Height", sub["height"])
        else:
            shape.number("SurfaceCubeInputs.Width", dims[0])
            shape.number("SurfaceCubeInputs.Height", dims[1])
            shape.number("SurfaceCubeInputs.Depth", dims[2])
        tools.append(shape)

    merge = _Tool("Merge3D1", "Merge3D")
    sources = [s["node"] for s in subjects] + ["Camera3D1"]
    for i, src in enumerate(sources, start=1):
        merge.link(f"SceneInput{i}", src)
        links.append({"from": src, "from_output": "Output", "to": "Merge3D1", "to_input": f"SceneInput{i}"})
    tools.append(merge)

    renderer = _Tool("Renderer3D1", "Renderer3D")
    renderer.number("GlobalOut", last)
    renderer.number("Width", width)
    renderer.number("Height", int(scene.render.height))
    renderer.link("SceneInput", "Merge3D1")
    renderer.value("RendererType", f"FuID {{ {lua_string('RendererOpenGL')} }}")
    links.append({"from": "Merge3D1", "from_output": "Output", "to": "Renderer3D1", "to_input": "SceneInput"})
    tools.append(renderer)

    saver = _Tool("Saver1", "Saver")
    saver.value("Clip", lua_string(f"{shot.id}_fusion.png"))
    saver.link("Input", "Renderer3D1")
    links.append({"from": "Renderer3D1", "from_output": "Output", "to": "Saver1", "to_input": "Input"})
    tools.append(saver)

    loaders = []
    for i, kind in enumerate(("id", "depth", "normal"), start=1):
        loader = _Tool(f"Loader{i}", "Loader")
        rel = f"../renders/{shot.id}_{kind}.png"
        loader.extra.append("Clips = {")
        loader.extra.append("\tClip {")
        loader.extra.append(f"\t\tFilename = {lua_string(rel)},")
        loader.extra.append(f"\t\tFormatID = {lua_string('PNGFormat')},")
        loader.extra.append("\t\tStartFrame = 0,")
        loader.extra.append("\t\tLength = 1,")
        loader.extra.append("\t}")
        loader.extra.append("},")
        loader.number("GlobalOut", last)
        tools.append(loader)
        loaders.append({"node": f"Loader{i}", "pass": kind, "file": f"renders/{shot.id}_{kind}.png"})

    record = {
        "camera": cam,
        "subjects": subjects,
        "shot_subjects": list(shot.subjects),
        "nodes": [{"name": t.name, "type": t.kind} for t in tools],
        "connections": links,
        "loaders": loaders,
        "saver": {"node": "Saver1", "clip": f"{shot.id}_fusion.png"},
    }
    return tools, record


def render_comp(scene: SceneIR, shot: Shot) -> tuple[str, dict[str, Any]]:
    tools, record = build_graph(scene, shot)
    last = frame_count(shot, scene.render.fps) - 1
    lines = [
        "Composition {",
        "\tCurrentTime = 0,",
        f"\t-- frame_rate = {int(scene.render.fps) if float(scene.render.fps).is_integer() else scene.render.fps},",
        f"\tRenderRange = {{ 0, {last} }},",
        f"\tGlobalRange = {{ 0, {last} }},",
        "\tTools = ordered() {",
    ]
    positions = {
        "Camera3D": (0.0, 0.0),
        "Merge3D": (330.0, 0.0),
        "Renderer3D": (440.0, 0.0),
        "Saver": (550.0, 0.0),
    }
    row = 0
    for tool in tools:
        if tool.kind in positions:
            pos = positions[tool.kind]
        elif tool.kind == "Shape3D":
            row += 1
            pos = (0.0, 33.0 * row)
        else:
            pos = (550.0, 33.0 * (1 + int(tool.name[-1])))
        lines += _render_tool(tool, pos)
    lines += ["\t},", "}", ""]
    record["frame_range"] = [0, last]
    record["frame_count"] = last + 1
    return "\n".join(lines), record


# ---------------------------------------------------------------- parity


def resolve_fusion_parity(scene: SceneIR) -> dict:
    projections = {s.camera.projection for s in scene.shots}
    if projections <= {"pinhole"}:
        lens = entry("lens_focal_length", "exact", "computed", 1.0, "focal length in mm from the vertical field of view and a 36 mm horizontal film back")
    else:
        lens = entry("lens_focal_length", "dropped", "downgraded", 0.0, "non-linear projection has no pinhole focal length")
    shapes = {h.shape for h in scene.all_hulls()}
    entries = [
        entry("camera_extrinsics", "exact", "computed", 1.0, "camera position and YXZ rotation in fusion coordinates (right-handed, Y-up, meters)"),
        lens,
        entry("subject_placement", "exact", "computed", 1.0, "one Shape3D proxy per actor and prop hull, placed at the hull center"),
        entry("compositing_node_graph", "exact", "computed", 1.0, "Camera3D, Shape3D, Merge3D, Renderer3D, Saver, and reference Loader nodes with explicit links"),
        entry(
            "subject_proxy_shape",
            "approximated" if "capsule" in shapes else "exact",
            "computed" if "capsule" in shapes else "computed",
            0.7 if "capsule" in shapes else 1.0,
            "capsule hulls become cylinders of the same radius and height" if "capsule" in shapes else "box hulls become cubes",
        ),
        entry("rig_skeleton_skinning", "dropped", "downgraded", 0.0, "subjects are hull proxies; no skeletal rigs or skinning"),
        entry("gpu_cycles_acceleration", "dropped", "downgraded", 0.0, "the comp uses the fusion OpenGL renderer; no path-traced GPU render is set up"),
        entry(
            "interactive_timeline_slots",
            "approximated",
            "computed",
            0.5,
            "one comp per shot with a render range from the shot duration at 24 fps; no edit timeline",
        ),
    ]
    summary = {s: sum(1 for e in entries if e["status"] == s) for s in STATUSES}
    return {"schema_version": "0.1", "target": TARGET, "entries": entries, "summary": summary}


# ---------------------------------------------------------------- exporter


class ResolveFusionExporter(TargetExporter):
    target = TARGET

    def __init__(self, emitter: DefaultPassEmitter | None = None) -> None:
        self.emitter = emitter
        self.compute_fallback: str | None = None

    def capabilities(self) -> dict[str, str]:
        return {e["capability"]: e["status"] for e in resolve_fusion_parity(SceneIR(scene_id="capabilities"))["entries"]}

    def export(self, scene: SceneIR, report: GateReport, out_dir: Path, **options: Any) -> Path:
        t0 = time.perf_counter()
        out_dir = Path(out_dir)
        check_bundle_output(scene, out_dir, TARGET)
        bundle = out_dir / f"{scene.scene_id}.{TARGET}.bundle"
        fusion = bundle / "fusion"
        renders = bundle / "renders"
        telemetry = bundle / "telemetry"
        for d in (fusion, renders, telemetry):
            d.mkdir(parents=True, exist_ok=True)

        backend = options.get("backend")
        device = backend.device() if backend is not None else "cpu"
        parity = resolve_fusion_parity(scene)
        dropped = int(parity["summary"]["dropped"])
        report.parity_dropped = dropped

        t_raster = time.perf_counter()
        shots_meta = []
        for order, shot in enumerate(scene.shots):
            c = render_controls(scene, shot, int(scene.render.width), int(scene.render.height))
            hit = c["id_mask"] > 0
            depth_img = _depth_png(c["depth"])
            normal_img = _normal_png(c["normal"], hit)
            id_img = Image.fromarray(c["id_rgb"], "RGB")
            depth_img.save(renders / f"{shot.id}_depth.png", format="PNG")
            normal_img.save(renders / f"{shot.id}_normal.png", format="PNG")
            id_img.save(renders / f"{shot.id}_id.png", format="PNG")
            strip = Image.new("RGB", (int(scene.render.width) * 3, int(scene.render.height)), (8, 8, 10))
            strip.paste(depth_img.convert("RGB"), (0, 0))
            strip.paste(normal_img, (int(scene.render.width), 0))
            strip.paste(id_img, (int(scene.render.width) * 2, 0))
            strip.save(renders / f"{shot.id}_contact_sheet.png", format="PNG")

            text, record = render_comp(scene, shot)
            (fusion / f"{shot.id}.comp").write_text(text, encoding="utf-8", newline="\n")
            shots_meta.append({
                "order": order,
                "shot_id": shot.id,
                "comp": f"fusion/{shot.id}.comp",
                "duration_s": r6(shot.duration_s),
                **record,
                **shot_references(scene, shot),
            })
        raster_ms = (time.perf_counter() - t_raster) * 1000.0

        manifest_f = {
            "schema_version": "0.1",
            "target": TARGET,
            "scene_id": scene.scene_id,
            "resolution": {"width": int(scene.render.width), "height": int(scene.render.height)},
            "frame_rate": int(scene.render.fps) if float(scene.render.fps).is_integer() else float(scene.render.fps),
            "shot_order": [s.id for s in scene.shots],
            "coordinate_convention": {
                "world": "right-handed, Y-up, meters; scene IR coordinates are written unchanged",
                "fusion_3d": "right-handed, Y-up; the default camera looks down -Z, +X right, +Y up",
                "rotation": "degrees, order YXZ (R = Ry * Rx * Rz)",
                "focal_length": "millimeters; aperture width and height in inches",
                "frames": "render range [0, frame_count - 1] at the configured fps from the shot duration",
                "loader_paths": "relative to the fusion/ directory",
            },
            "subjects": scene_subjects(scene),
            "scene_config": scene.config.to_dict(),
            "actors": [a.to_dict() for a in scene.actors],
            "interactions": [i.to_dict() for i in scene.all_interactions()],
            "dialogue": [d.to_dict() for d in scene.all_dialogue()],
            "markers": [
                {"frame": d.start_frame, "kind": "dialogue", "speaker": d.speaker, "text": d.text, "shot_id": d.shot_id}
                for d in scene.all_dialogue()
            ] + [
                {"frame": i.start_frame, "kind": "interaction", "interaction": i.kind, "prop_id": i.prop_id, "shot_id": i.shot_id}
                for i in scene.all_interactions()
            ],
            "shots": shots_meta,
        }
        (fusion / "fusion_manifest.json").write_text(json.dumps(manifest_f, indent=2, sort_keys=True) + "\n", encoding="utf-8")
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
            "quarantined": report.quarantined,
            "files": files,
            "stat_block": {
                "compute_device": device,
                "compute_fallback": self.compute_fallback,
                "shot_count": len(scene.shots),
                "frame_count": sum(frame_count(s, scene.render.fps) for s in scene.shots),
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

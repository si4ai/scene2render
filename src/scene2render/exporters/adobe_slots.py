"""adobe_slots target exporter: JSON slot manifest + ExtendScript (.jsx) + editorial handoffs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from scene2render import __version__
from scene2render.emitters.default_pass import DefaultPassEmitter
from scene2render.exporters.bundle import DEV_KEY, DEV_KEY_ID, load_key, sha256_file, sign_manifest
from scene2render.exporters.editorial import write_editorial_handoffs
from scene2render.exporters.parity import STATUSES, entry
from scene2render.gates.engine import GateReport
from scene2render.interfaces import TargetExporter
from scene2render.ir.identifiers import check_bundle_output
from scene2render.ir.models import SceneIR

TARGET = "adobe_slots"


def adobe_slots_parity(scene: SceneIR, device: str = "cpu") -> dict[str, Any]:
    entries = [
        entry(
            "adobe_extendscript",
            "approximated",
            "estimated",
            0.5,
            "schema-tested only; not live-app-verified (extendscript template and slot manifest)",
        ),
        entry(
            "interactive_timeline_slots",
            "approximated",
            "estimated",
            0.6,
            "schema-tested only; not live-app-verified (shot slots, dialogue text layers, interaction markers)",
        ),
        entry("coordinate_authority", "exact", "computed", 1.0, "right-handed Y-up meters normalized into slot metadata"),
        entry("continuity_rules", "exact", "computed", 1.0, "framing, 180-degree, and motion gates run pre-export"),
        entry("editorial_handoffs", "exact", "computed", 1.0, "srt subtitles, cmx 3600 edl, and otio json timeline"),
        entry("lens_optics", "dropped", "downgraded", 0.0, "3d optical depth of field is not evaluated in 2d slot manifest"),
        entry("static_dynamic_caches", "dropped", "downgraded", 0.0, "world caches are not consumed by slot templates"),
        entry("compute", "exact", "measured", 1.0, f"device {device}"),
    ]
    summary = {s: sum(1 for e in entries if e["status"] == s) for s in STATUSES}
    return {"schema_version": "0.1", "target": TARGET, "entries": entries, "summary": summary}


def build_slot_manifest(scene: SceneIR) -> dict[str, Any]:
    fps = float(scene.render.fps)
    fps_val: int | float = int(fps) if fps.is_integer() else fps
    shot_slots: list[dict[str, Any]] = []
    dialogue_layers: list[dict[str, Any]] = []
    interaction_markers: list[dict[str, Any]] = []

    offset_f = 0
    for order, shot in enumerate(scene.shots):
        dur_f = max(1, int(round(max(shot.duration_s, 1.0 / fps) * fps)))
        shot_slots.append({
            "order": order,
            "slot_id": f"slot_{order + 1:02d}_{shot.id}",
            "shot_id": shot.id,
            "start_frame": offset_f,
            "duration_frames": dur_f,
            "duration_s": round(shot.duration_s, 6),
            "cut": shot.cut,
            "subjects": list(shot.subjects),
            "asset_ref": f"renders/{shot.id}_preview.png",
            "id_ref": f"renders/{shot.id}_id.png",
            "camera": {
                "position": list(shot.camera.position),
                "look_at": list(shot.camera.look_at),
                "fov_y_deg": shot.camera.fov_y_deg,
            },
        })
        for line in scene.all_dialogue(shot):
            dialogue_layers.append({
                "shot_id": shot.id,
                "speaker": line.speaker,
                "listener": line.listener,
                "text": line.text,
                "start_frame": offset_f + line.start_frame,
                "end_frame": offset_f + line.end_frame,
            })
        for inter in scene.all_interactions(shot):
            interaction_markers.append({
                "shot_id": shot.id,
                **inter.to_dict(),
                "timeline_start_frame": offset_f + inter.start_frame,
                "timeline_end_frame": offset_f + inter.end_frame,
            })
        offset_f += dur_f

    return {
        "schema_version": "0.1",
        "target": TARGET,
        "verification_status": "schema-tested only; not live-app-verified",
        "scene_id": scene.scene_id,
        "composition": {
            "width": int(scene.render.width),
            "height": int(scene.render.height),
            "fps": fps_val,
            "total_frames": offset_f,
            "duration_s": round(offset_f / fps, 6),
            "color_space": scene.config.color_space,
            "style": scene.config.style,
        },
        "scene_config": scene.config.to_dict(),
        "actors": [a.to_dict() for a in scene.actors],
        "shots": shot_slots,
        "dialogue_layers": dialogue_layers,
        "interaction_markers": interaction_markers,
        "editorial": {
            "srt": "editorial/dialogue.srt",
            "edl": "editorial/cut_list.edl",
            "otio": "editorial/timeline.otio.json",
        },
    }


def build_extendscript(manifest: dict[str, Any]) -> str:
    comp = manifest["composition"]
    name = json.dumps(str(manifest["scene_id"]))
    w = int(comp["width"])
    h = int(comp["height"])
    fps = float(comp["fps"])
    dur = max(0.1, float(comp["duration_s"]))

    lines = [
        "// Auto-generated by scene2render (adobe_slots). Schema-tested only; not live-app-verified.",
        "(function () {",
        "  if (typeof app === 'undefined' || !app.project) {",
        "    return;",
        "  }",
        "  app.beginUndoGroup('scene2render_build_comp');",
        f"  var comp = app.project.items.addComp({name}, {w}, {h}, 1.0, {dur:.6f}, {fps:g});",
    ]
    for slot in manifest["shots"]:
        sname = json.dumps(str(slot["slot_id"]))
        t0 = float(slot["start_frame"]) / fps
        tdur = float(slot["duration_frames"]) / fps
        lines.append(f"  var slotLayer = comp.layers.addSolid([0.14, 0.16, 0.2], {sname}, {w}, {h}, 1.0, {tdur:.6f});")
        lines.append(f"  slotLayer.startTime = {t0:.6f};")
    for dl in manifest["dialogue_layers"]:
        txt = json.dumps(f"{str(dl['speaker']).upper()}: {dl['text']}")
        t0 = float(dl["start_frame"]) / fps
        t1 = max(t0 + 0.1, float(dl["end_frame"]) / fps)
        lines.append(f"  var textLayer = comp.layers.addText({txt});")
        lines.append(f"  textLayer.inPoint = {t0:.6f};")
        lines.append(f"  textLayer.outPoint = {t1:.6f};")
    for mk in manifest["interaction_markers"]:
        comment = json.dumps(f"{mk['kind']}: {mk['actor_id']} -> {mk['prop_id']}")
        t0 = float(mk["timeline_start_frame"]) / fps
        lines.append(f"  comp.markerProperty.setValueAtTime({t0:.6f}, new MarkerValue({comment}));")
    lines.extend([
        "  app.endUndoGroup();",
        "})();",
        "",
    ])
    return "\n".join(lines)


class AdobeSlotsExporter(TargetExporter):
    target = TARGET

    def __init__(self, emitter: DefaultPassEmitter | None = None) -> None:
        self.emitter = emitter or DefaultPassEmitter()
        self.compute_fallback: str | None = None

    def capabilities(self) -> dict[str, str]:
        return {e["capability"]: e["status"] for e in adobe_slots_parity(SceneIR(scene_id="capabilities"))["entries"]}

    def export(self, scene: SceneIR, report: GateReport, out_dir: Path, **options: Any) -> Path:
        t0 = time.perf_counter()
        out_dir = Path(out_dir)
        check_bundle_output(scene, out_dir, TARGET)
        bundle = out_dir / f"{scene.scene_id}.{TARGET}.bundle"
        adobe_dir = bundle / "adobe"
        renders = bundle / "renders"
        telemetry = bundle / "telemetry"
        for d in (adobe_dir, renders, telemetry):
            d.mkdir(parents=True, exist_ok=True)

        backend = options.get("backend") or self.emitter.backend
        device = backend.device() if backend is not None else "cpu"
        parity = adobe_slots_parity(scene, device)
        dropped = int(parity["summary"]["dropped"])
        report.parity_dropped = dropped

        t_raster = time.perf_counter()
        for shot in scene.shots:
            passes = self.emitter.render_shot(scene, shot, frame_idx=0)
            passes["id"].save(renders / f"{shot.id}_id.png", format="PNG")
            passes["overlay"].save(renders / f"{shot.id}_preview.png", format="PNG")
        raster_ms = (time.perf_counter() - t_raster) * 1000.0

        slot_manifest = build_slot_manifest(scene)
        (adobe_dir / "slot_manifest.json").write_text(
            json.dumps(slot_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
        (adobe_dir / "build_comp.jsx").write_text(
            build_extendscript(slot_manifest), encoding="utf-8", newline="\n"
        )
        write_editorial_handoffs(scene, bundle)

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
                "frame_count": int(slot_manifest["composition"]["total_frames"]),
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

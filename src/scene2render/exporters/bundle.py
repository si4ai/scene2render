"""Signed, creator-licensed bundles and offline verification."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from pathlib import Path
from typing import Any

from scene2render import __version__
from scene2render.emitters.default_pass import DefaultPassEmitter
from scene2render.errors import Scene2RenderError
from scene2render.exporters.editorial import write_editorial_handoffs
from scene2render.exporters.parity import default_pass_parity
from scene2render.gates.engine import GateReport
from scene2render.interfaces import TargetExporter
from scene2render.ir.identifiers import check_bundle_output
from scene2render.ir.models import SceneIR

DEV_KEY_ID = "dev-integrity"
DEV_KEY = b"scene2render-dev-integrity-key"


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_key(path: str | None) -> tuple[bytes, str] | None:
    key_path = path or os.environ.get("SCENE2RENDER_SIGNING_KEY")
    if not key_path:
        return None
    p = Path(key_path)
    if not p.is_file():
        raise Scene2RenderError("signing key file not found")
    data = p.read_bytes().strip()
    if not data:
        raise Scene2RenderError("signing key file is empty")
    return data, p.stem


def sign_manifest(manifest: dict, key: bytes) -> str:
    body = {k: v for k, v in manifest.items() if k != "signatures"}
    return hmac.new(key, canonical(body), hashlib.sha256).hexdigest()


def _safe_rel(bundle: Path, rel: str) -> Path:
    if not rel or rel.startswith("/") or "\\" in rel or ".." in Path(rel).parts:
        raise Scene2RenderError(f"unsafe bundle path: {rel}")
    target = (bundle / rel).resolve()
    if bundle.resolve() not in target.parents and target != bundle.resolve():
        raise Scene2RenderError(f"unsafe bundle path: {rel}")
    return target


class DefaultAnimatronicExporter(TargetExporter):
    target = "default_pass"

    def __init__(self, emitter: DefaultPassEmitter | None = None) -> None:
        self.emitter = emitter or DefaultPassEmitter()
        self.compute_fallback: str | None = None

    def capabilities(self) -> dict[str, str]:
        return {
            "lens_optics": "exact",
            "cuts_and_motion": "approximated",
            "static_dynamic_caches": "dropped",
            "disocclusion": "dropped",
            "coordinate_authority": "exact",
            "instance_identity": "approximated",
            "continuity_rules": "exact",
            "compute": "exact",
        }

    def export(self, scene: SceneIR, report: GateReport, out_dir: Path, **options: Any) -> Path:
        t0 = time.perf_counter()
        out_dir = Path(out_dir)
        check_bundle_output(scene, out_dir, "default_pass")
        bundle = out_dir / f"{scene.scene_id}.default_pass.bundle"
        payload = bundle / "payload"
        telemetry = bundle / "telemetry"
        payload.mkdir(parents=True, exist_ok=True)
        telemetry.mkdir(parents=True, exist_ok=True)

        backend = options.get("backend") or self.emitter.backend
        device = backend.device() if backend is not None else "cpu"
        parity = default_pass_parity(scene, device)
        dropped = int(parity["summary"]["dropped"])
        report.parity_dropped = dropped
        quarantined = report.quarantined

        image_format = str(options.get("image_format") or "png")
        video_format = str(options.get("video_format") or "none")
        t_raster = time.perf_counter()
        self.emitter.emit(scene, payload, image_format=image_format, video_format=video_format)
        raster_ms = (time.perf_counter() - t_raster) * 1000.0
        if scene.all_dialogue() or scene.all_interactions():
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
            "bundle_id": f"{scene.scene_id}.default_pass",
            "scene_id": scene.scene_id,
            "target": self.target,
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
        if key_info is None:
            key, key_id = DEV_KEY, DEV_KEY_ID
        else:
            key, key_id = key_info
        manifest["signatures"] = [{"alg": "hmac-sha256", "key_id": key_id, "value": sign_manifest(manifest, key)}]
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return bundle


def verify_bundle(bundle: Path, signing_key: str | None = None) -> dict:
    bundle = Path(bundle)
    manifest_path = bundle / "manifest.json"
    if not manifest_path.is_file():
        raise Scene2RenderError("manifest.json is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    sigs = manifest.get("signatures") or []
    if not sigs:
        errors.append("bundle is unsigned")
    else:
        sig = sigs[0]
        if sig.get("alg") != "hmac-sha256":
            errors.append("unsupported signature algorithm")
        else:
            key_info = load_key(signing_key)
            if sig.get("key_id") == DEV_KEY_ID and key_info is None:
                key = DEV_KEY
            elif key_info is None:
                errors.append("signing key required for this key_id")
                key = None
            else:
                key = key_info[0]
            if key is not None:
                expected = sign_manifest(manifest, key)
                if not hmac.compare_digest(expected, str(sig.get("value", ""))):
                    errors.append("signature mismatch")
    for item in manifest.get("files") or []:
        rel = str(item.get("path", ""))
        try:
            path = _safe_rel(bundle, rel)
        except Scene2RenderError as exc:
            errors.append(str(exc))
            continue
        if not path.is_file():
            errors.append(f"missing file {rel}")
            continue
        if sha256_file(path) != item.get("sha256"):
            errors.append(f"digest mismatch {rel}")
        if path.stat().st_size != item.get("size_bytes"):
            errors.append(f"size mismatch {rel}")
    return {
        "ok": not errors,
        "bundle": bundle.name,
        "scene_id": manifest.get("scene_id"),
        "key_id": (sigs[0].get("key_id") if sigs else None),
        "license": manifest.get("license"),
        "quarantined": manifest.get("quarantined"),
        "errors": errors,
    }

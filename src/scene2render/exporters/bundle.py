"""Signed, creator-licensed bundles and offline verification."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable

from scene2render import __version__
from scene2render.emitters.default_pass import DefaultPassEmitter
from scene2render.errors import Scene2RenderError
from scene2render.exporters.editorial import write_editorial_handoffs
from scene2render.exporters.parity import default_pass_parity
from scene2render.gates.engine import GateReport
from scene2render.interfaces import TargetExporter
from scene2render.ir.identifiers import check_bundle_output
from scene2render.ir.models import SceneIR
from scene2render.trust import (
    DEV_KEY,
    DEV_KEY_ID,
    HMAC_ALG,
    KeyRecord,
    KeyRing,
    canonical_json,
    load_hmac_key,
    safe_bundle_rel,
    sha256_file,
    sign_manifest_with_record,
    verify_bundle_trust,
)

canonical = canonical_json
load_key = load_hmac_key
_safe_rel = safe_bundle_rel


def sign_manifest(manifest: dict, key: bytes) -> str:
    body = {k: v for k, v in manifest.items() if k != "signatures"}
    return hmac.new(key, canonical(body), hashlib.sha256).hexdigest()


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
        keyring: KeyRing | None = options.get("keyring")
        if keyring is not None:
            record = keyring.active_key()
            if record is None:
                raise Scene2RenderError("keyring has no active signing key")
        else:
            key_info = load_key(options.get("signing_key"))
            if key_info is None:
                record = KeyRecord(key_id=DEV_KEY_ID, algorithm=HMAC_ALG, secret=DEV_KEY)
            else:
                record = KeyRecord(key_id=key_info[1], algorithm=HMAC_ALG, secret=key_info[0])
        manifest["signatures"] = [sign_manifest_with_record(manifest, record)]
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return bundle


def _verify_hmac_sig(manifest: dict, key: bytes, sig: dict) -> bool:
    expected = sign_manifest(manifest, key)
    if not hmac.compare_digest(expected, str(sig.get("value", ""))):
        return False
    return True


def verify_bundle(
    bundle: Path,
    signing_key: str | None = None,
    *,
    keyring: KeyRing | None = None,
    revoked_key_ids: Iterable[str] | None = None,
) -> dict:
    result = verify_bundle_trust(
        bundle,
        signing_key,
        keyring=keyring,
        revoked_key_ids=revoked_key_ids,
    )
    if keyring is None and result["ok"] and result.get("algorithm") == HMAC_ALG:
        manifest = json.loads((Path(bundle) / "manifest.json").read_text(encoding="utf-8"))
        sigs = manifest.get("signatures") or []
        key_info = load_key(signing_key)
        key = DEV_KEY if (sigs and sigs[0].get("key_id") == DEV_KEY_ID and key_info is None) else (key_info[0] if key_info else None)
        if sigs and key is not None and not _verify_hmac_sig(manifest, key, sigs[0]):
            result["ok"] = False
            result["errors"].append("signature mismatch")
    return result

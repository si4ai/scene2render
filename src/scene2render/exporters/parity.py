"""Parity receipts: exact, approximated, or dropped, with provenance and confidence."""

from __future__ import annotations

from scene2render.ir.models import SceneIR
from scene2render.lighting import lighting_parity_entry

STATUSES = ("exact", "approximated", "dropped")
PROVENANCE = ("measured", "computed", "estimated", "downgraded")


def entry(capability: str, status: str, provenance: str, confidence: float, note: str = "") -> dict:
    if status not in STATUSES:
        raise ValueError(status)
    if provenance not in PROVENANCE:
        raise ValueError(provenance)
    return {
        "capability": capability,
        "status": status,
        "provenance": provenance,
        "confidence": float(confidence),
        "note": note,
    }


def default_pass_parity(scene: SceneIR, device: str = "cpu") -> dict:
    projections = {s.camera.projection for s in scene.shots}
    if projections <= {"pinhole"}:
        lens = entry("lens_optics", "exact", "computed", 1.0, "pinhole cameras")
    else:
        lens = entry("lens_optics", "dropped", "downgraded", 0.0, "non-linear projection is not rendered in 0.1")
    cuts = {s.cut for s in scene.shots}
    if cuts <= {"hard"}:
        cut = entry("cuts_and_motion", "approximated", "computed", 0.6, "one still per shot; no motion blur")
    else:
        cut = entry("cuts_and_motion", "dropped", "downgraded", 0.0, "match cuts and continuous motion are not rendered in 0.1")
    entries = [
        lens,
        cut,
        entry("static_dynamic_caches", "dropped", "downgraded", 0.0, "world cache lands in a later milestone"),
        entry("disocclusion", "dropped", "downgraded", 0.0, f"policy {scene.disocclusion.mode} is recorded, not rendered"),
        entry("coordinate_authority", "exact", "computed", 1.0, "normalized to right-handed Y-up meters"),
        entry("instance_identity", "approximated", "computed", 0.7, "instance ID colors; no appearance banks"),
        entry("continuity_rules", "exact", "computed", 1.0, "framing and 180-degree gates"),
        lighting_parity_entry(scene),
        entry("compute", "exact", "measured", 1.0, f"device {device}"),
    ]
    summary = {s: sum(1 for e in entries if e["status"] == s) for s in STATUSES}
    return {"schema_version": "0.1", "target": "default_pass", "entries": entries, "summary": summary}

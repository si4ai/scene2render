"""Dedicated lighting and IBL provenance model (outside exporters/)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from scene2render.errors import Scene2RenderError
from scene2render.ir.models import SceneIR

IBL_MODES = ("baked", "dynamic", "inferred")


@dataclass(frozen=True)
class IBLSpec:
    """Image-based lighting provenance specification."""

    mode: str = "inferred"
    source: str = "inferred_studio_rig"
    confidence: float = 0.55
    intensity: float = 1.0
    color_temp_k: float = 5600.0
    environment_ref: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": self.mode,
            "source": self.source,
            "confidence": round(float(self.confidence), 4),
            "intensity": round(float(self.intensity), 4),
            "color_temp_k": round(float(self.color_temp_k), 1),
        }
        if self.environment_ref:
            out["environment_ref"] = self.environment_ref
        return out


@dataclass(frozen=True)
class LightingProvenance:
    """Resolved lighting and IBL provenance for a normalized SceneIR."""

    mode: str
    source: str
    confidence: float
    intensity: float
    color_temp_k: float
    ibl: IBLSpec
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "source": self.source,
            "confidence": round(float(self.confidence), 4),
            "intensity": round(float(self.intensity), 4),
            "color_temp_k": round(float(self.color_temp_k), 1),
            "ibl": self.ibl.to_dict(),
            "notes": list(self.notes),
        }


def _estimate_color_temp_k(bg_rgb: tuple[int, int, int]) -> float:
    r, _, b = bg_rgb
    delta = (float(b) - float(r)) / 255.0
    return max(2800.0, min(9000.0, 5600.0 + delta * 1800.0))


def resolve_lighting_provenance(scene: SceneIR) -> LightingProvenance:
    """Resolve lighting/IBL provenance tags, confidence, intensity, and color temperature."""
    mode = str(scene.lighting.provenance or "inferred").strip().lower()
    if mode not in IBL_MODES:
        raise Scene2RenderError(
            f"unknown lighting provenance mode: {mode!r} (choose {', '.join(IBL_MODES)})"
        )
    env_ref = scene.lighting.environment_ref
    rig = scene.config.lighting
    intensity = round(max(0.1, 1.0 + float(rig.ambient) * 0.5), 4)
    color_temp_k = round(_estimate_color_temp_k(rig.background_rgb), 1)
    notes: list[str] = []

    if mode == "baked":
        source = env_ref or "baked_ibl_map"
        confidence = 0.95 if env_ref else 0.85
        notes.append(
            f"baked IBL environment from {source}" if env_ref else "baked IBL mode without explicit environment_ref"
        )
    elif mode == "dynamic":
        source = env_ref or "scene_key_rig"
        confidence = 0.90
        notes.append(
            f"dynamic rig key=({rig.key_azimuth_deg:.1f}deg, {rig.key_elevation_deg:.1f}deg) fill={rig.fill_ratio:.2f}"
        )
    else:
        source = env_ref or "inferred_studio_rig"
        confidence = 0.55
        notes.append("lighting inferred from default studio rig; no baked IBL supplied")

    ibl = IBLSpec(
        mode=mode,
        source=source,
        confidence=confidence,
        intensity=intensity,
        color_temp_k=color_temp_k,
        environment_ref=env_ref,
    )
    return LightingProvenance(
        mode=mode,
        source=source,
        confidence=confidence,
        intensity=intensity,
        color_temp_k=color_temp_k,
        ibl=ibl,
        notes=tuple(notes),
    )


def lighting_parity_entry(scene: SceneIR) -> dict[str, Any]:
    """Emit an honest lighting_ibl entry compatible with parity_report.v0.1."""
    prov = resolve_lighting_provenance(scene)
    if prov.mode == "baked":
        status = "exact"
        provenance = "measured"
        note = f"baked IBL ({prov.source}, {prov.color_temp_k:.0f}K)"
    elif prov.mode == "dynamic":
        status = "exact"
        provenance = "computed"
        note = f"dynamic lighting rig ({prov.source}, {prov.color_temp_k:.0f}K)"
    else:
        status = "approximated"
        provenance = "estimated"
        note = f"inferred lighting ({prov.source}, {prov.color_temp_k:.0f}K)"
    return {
        "capability": "lighting_ibl",
        "status": status,
        "provenance": provenance,
        "confidence": float(prov.confidence),
        "note": note,
    }

"""Optional scene-level configuration blocks: style, color space, coordinates, quality, lighting, tolerances."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from scene2render.errors import Scene2RenderError

ART_STYLES = ("cel_outline", "storyboard_line", "shaded_3d")
COLOR_SPACES = ("srgb", "rec709", "linear", "acescg")
UNIT_ALIASES: dict[str, str] = {
    "m": "m",
    "meters": "m",
    "cm": "cm",
    "centimeters": "cm",
    "mm": "mm",
    "millimeters": "mm",
    "ft": "ft",
    "feet": "ft",
}
UNIT_TO_CANONICAL: dict[str, str] = {
    "m": "meters",
    "cm": "centimeters",
    "mm": "millimeters",
    "ft": "feet",
}
UP_AXES = ("Y", "Z")
HANDEDNESSES = ("right", "left")
QUALITY_PRESETS = ("draft", "preview", "final")


@dataclass
class CoordinatesConfig:
    units: str = "m"
    up_axis: str = "Y"
    handedness: str = "right"

    def frame_dict(self) -> dict[str, str]:
        return {
            "up": "z_up" if self.up_axis == "Z" else "y_up",
            "handedness": self.handedness,
            "units": UNIT_TO_CANONICAL[self.units],
        }

    def to_dict(self) -> dict[str, str]:
        return {"units": self.units, "up_axis": self.up_axis, "handedness": self.handedness}


@dataclass
class QualityConfig:
    seed: int = 0
    samples: int = 64
    preset: str = "preview"

    def to_dict(self) -> dict[str, Any]:
        return {"seed": int(self.seed), "samples": int(self.samples), "preset": self.preset}


@dataclass
class LightingConfig:
    key_azimuth_deg: float = 35.0
    key_elevation_deg: float = 48.0
    fill_ratio: float = 0.35
    rim_ratio: float = 0.25
    ambient: float = 0.22
    background_rgb: tuple[int, int, int] = (232, 238, 246)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key_azimuth_deg": float(self.key_azimuth_deg),
            "key_elevation_deg": float(self.key_elevation_deg),
            "fill_ratio": float(self.fill_ratio),
            "rim_ratio": float(self.rim_ratio),
            "ambient": float(self.ambient),
            "background_rgb": list(self.background_rgb),
        }


@dataclass
class TolerancesConfig:
    action_safe_margin: float = 0.05
    title_safe_margin: float = 0.10
    axis_180_leeway_deg: float = 5.0
    audit_min_iou: float = 0.6
    audit_max_drift: float = 0.08
    # Optional contacts-gate tolerances; None means the gate default.
    contact_tolerance_m: float | None = None
    contact_overlap_fraction: float | None = None

    def to_dict(self) -> dict[str, float]:
        out: dict[str, float] = {
            "action_safe_margin": float(self.action_safe_margin),
            "title_safe_margin": float(self.title_safe_margin),
            "axis_180_leeway_deg": float(self.axis_180_leeway_deg),
            "audit_min_iou": float(self.audit_min_iou),
            "audit_max_drift": float(self.audit_max_drift),
        }
        if self.contact_tolerance_m is not None:
            out["contact_tolerance_m"] = float(self.contact_tolerance_m)
        if self.contact_overlap_fraction is not None:
            out["contact_overlap_fraction"] = float(self.contact_overlap_fraction)
        return out


@dataclass
class SceneConfig:
    style: str = "cel_outline"
    color_space: str = "srgb"
    coordinates: CoordinatesConfig = field(default_factory=CoordinatesConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    lighting: LightingConfig = field(default_factory=LightingConfig)
    tolerances: TolerancesConfig = field(default_factory=TolerancesConfig)
    configured: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "style": self.style,
            "color_space": self.color_space,
            "coordinates": self.coordinates.to_dict(),
            "quality": self.quality.to_dict(),
            "lighting": self.lighting.to_dict(),
            "tolerances": self.tolerances.to_dict(),
        }


def _parse_rgb(raw: Any) -> tuple[int, int, int]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise Scene2RenderError("background_rgb must be three integers 0..255")
    vals = []
    for c in raw:
        iv = int(c)
        if iv < 0 or iv > 255:
            raise Scene2RenderError("background_rgb components must be between 0 and 255")
        vals.append(iv)
    return (vals[0], vals[1], vals[2])


def _parse_coordinates(raw: Any) -> CoordinatesConfig:
    if raw is None:
        return CoordinatesConfig()
    if not isinstance(raw, dict):
        raise Scene2RenderError("config.coordinates must be a mapping")
    units_raw = str(raw.get("units", "m")).strip().lower()
    if units_raw not in UNIT_ALIASES:
        raise Scene2RenderError(f"unsupported config.coordinates.units {units_raw!r}")
    up_raw = str(raw.get("up_axis", "Y")).strip().upper()
    if up_raw in {"Y_UP", "Y"}:
        up_axis = "Y"
    elif up_raw in {"Z_UP", "Z"}:
        up_axis = "Z"
    else:
        raise Scene2RenderError(f"unsupported config.coordinates.up_axis {up_raw!r}")
    handed = str(raw.get("handedness", "right")).strip().lower()
    if handed not in HANDEDNESSES:
        raise Scene2RenderError(f"unsupported config.coordinates.handedness {handed!r}")
    return CoordinatesConfig(units=UNIT_ALIASES[units_raw], up_axis=up_axis, handedness=handed)


def _parse_quality(raw: Any) -> QualityConfig:
    if raw is None:
        return QualityConfig()
    if not isinstance(raw, dict):
        raise Scene2RenderError("config.quality must be a mapping")
    seed = int(raw.get("seed", 0))
    samples = int(raw.get("samples", 64))
    if samples <= 0:
        raise Scene2RenderError("config.quality.samples must be positive")
    preset = str(raw.get("preset", "preview")).strip().lower()
    if preset not in QUALITY_PRESETS:
        raise Scene2RenderError(f"unsupported config.quality.preset {preset!r}")
    return QualityConfig(seed=seed, samples=samples, preset=preset)


def _parse_lighting(raw: Any) -> LightingConfig:
    if raw is None:
        return LightingConfig()
    if not isinstance(raw, dict):
        raise Scene2RenderError("config.lighting must be a mapping")
    bg = _parse_rgb(raw["background_rgb"]) if "background_rgb" in raw else (232, 238, 246)
    return LightingConfig(
        key_azimuth_deg=float(raw.get("key_azimuth_deg", 35.0)),
        key_elevation_deg=float(raw.get("key_elevation_deg", 48.0)),
        fill_ratio=float(raw.get("fill_ratio", 0.35)),
        rim_ratio=float(raw.get("rim_ratio", 0.25)),
        ambient=float(raw.get("ambient", 0.22)),
        background_rgb=bg,
    )


def _parse_tolerances(raw: Any) -> TolerancesConfig:
    if raw is None:
        return TolerancesConfig()
    if not isinstance(raw, dict):
        raise Scene2RenderError("config.tolerances must be a mapping")
    contact_tol = raw.get("contact_tolerance_m")
    overlap = raw.get("contact_overlap_fraction")
    if contact_tol is not None and float(contact_tol) < 0:
        raise Scene2RenderError("config.tolerances.contact_tolerance_m must not be negative")
    if overlap is not None and not (0 < float(overlap) <= 1):
        raise Scene2RenderError("config.tolerances.contact_overlap_fraction must be in (0, 1]")
    return TolerancesConfig(
        contact_tolerance_m=None if contact_tol is None else float(contact_tol),
        contact_overlap_fraction=None if overlap is None else float(overlap),
        action_safe_margin=float(raw.get("action_safe_margin", 0.05)),
        title_safe_margin=float(raw.get("title_safe_margin", 0.10)),
        axis_180_leeway_deg=float(raw.get("axis_180_leeway_deg", 5.0)),
        audit_min_iou=float(raw.get("audit_min_iou", 0.6)),
        audit_max_drift=float(raw.get("audit_max_drift", 0.08)),
    )


def resolve_scene_config(raw: Any) -> SceneConfig:
    if raw is None:
        return SceneConfig(configured=False)
    if not isinstance(raw, dict):
        raise Scene2RenderError("config must be a mapping")
    style = str(raw.get("style", "cel_outline")).strip().lower()
    if style not in ART_STYLES:
        raise Scene2RenderError(f"unsupported config.style {style!r}")
    cs = str(raw.get("color_space", "srgb")).strip().lower()
    if cs not in COLOR_SPACES:
        raise Scene2RenderError(f"unsupported config.color_space {cs!r}")
    return SceneConfig(
        style=style,
        color_space=cs,
        coordinates=_parse_coordinates(raw.get("coordinates")),
        quality=_parse_quality(raw.get("quality")),
        lighting=_parse_lighting(raw.get("lighting")),
        tolerances=_parse_tolerances(raw.get("tolerances")),
        configured=True,
    )

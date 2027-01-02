"""Scene IR schema migrations: draft (0.0) -> 0.1 -> 0.2.

- A document with no schema_version, or "0.0", is the pre-release draft. It
  upcasts to "0.1" by default, as earlier releases did. Pass target="0.2" to
  carry it on to "0.2" in one call.
- "0.1" upcasts to "0.2": a normalized "timing" block is added with
  shutter_angle_deg 180.0 and beat_markers [], and every existing field is
  kept as it was. An existing "timing" mapping keeps its own values.
- "0.2" passes through unchanged, so upcasting is idempotent.
- Any other version is refused.
"""

from __future__ import annotations

import copy

CURRENT = "0.2"
LEGACY_CURRENT = "0.1"
DEFAULT_SHUTTER_ANGLE_DEG = 180.0


class UpcastError(ValueError):
    pass


def _draft_to_v01(doc: dict) -> dict:
    out = copy.deepcopy(doc)
    if "scene_id" not in out and "id" in out:
        out["scene_id"] = out.pop("id")
    frame = out.get("frame")
    if not isinstance(frame, dict):
        frame = {}
    tags = list(frame.get("drift_tags", []))
    if not frame:
        tags.append("frame:defaulted_to_canonical")
    out["frame"] = {
        **frame,
        "up": frame.get("up", "y_up"),
        "handedness": frame.get("handedness", "right"),
        "units": frame.get("units", "meters"),
        "time_units": frame.get("time_units", "seconds"),
        "drift_tags": tags,
    }
    out["schema_version"] = LEGACY_CURRENT
    return out


def _v01_to_v02(doc: dict) -> dict:
    out = copy.deepcopy(doc)
    timing = out.get("timing")
    if timing is None:
        timing = {}
    if not isinstance(timing, dict):
        raise UpcastError("timing must be a mapping")
    timing = dict(timing)
    timing.setdefault("shutter_angle_deg", DEFAULT_SHUTTER_ANGLE_DEG)
    timing.setdefault("beat_markers", [])
    out["timing"] = timing
    out["schema_version"] = CURRENT
    return out


def upcast(doc: dict, target: str | None = None) -> dict:
    """Return an upcast copy of a Scene IR dict.

    target is "0.1" or "0.2". With no target, a draft stops at "0.1" and a
    "0.1" document goes to "0.2".
    """
    if not isinstance(doc, dict):
        raise UpcastError("scene document must be a mapping")
    version = str(doc.get("schema_version", "0.0"))
    if target is not None and target not in (LEGACY_CURRENT, CURRENT):
        raise UpcastError(f"unsupported target schema_version {target!r}")
    if version not in ("0.0", LEGACY_CURRENT, CURRENT):
        raise UpcastError(f"cannot upcast schema_version {version!r}")
    if version == CURRENT:
        if target == LEGACY_CURRENT:
            raise UpcastError("cannot downcast schema_version '0.2' to '0.1'")
        return copy.deepcopy(doc)
    if version == LEGACY_CURRENT:
        if target == LEGACY_CURRENT:
            return copy.deepcopy(doc)
        return _v01_to_v02(doc)
    out = _draft_to_v01(doc)
    if target == CURRENT:
        out = _v01_to_v02(out)
    return out

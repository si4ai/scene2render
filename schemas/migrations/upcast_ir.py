"""Upcast older Scene IR documents to v0.1.

Usage: python schemas/migrations/upcast_ir.py INPUT.json [OUTPUT.json]

Rules:
- A document with no schema_version, or "0.0", is treated as the pre-release
  draft: "id" becomes "scene_id", and a missing frame becomes the canonical
  right-handed Y-up meters/seconds frame with a drift tag.
- "0.1" passes through unchanged.
- Any other version is refused.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

CURRENT = "0.1"


class UpcastError(ValueError):
    pass


def upcast(doc: dict) -> dict:
    version = str(doc.get("schema_version", "0.0"))
    if version == CURRENT:
        return copy.deepcopy(doc)
    if version != "0.0":
        raise UpcastError(f"cannot upcast schema_version {version!r} to {CURRENT}")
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
    out["schema_version"] = CURRENT
    return out


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    doc = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    out = upcast(doc)
    text = json.dumps(out, indent=2, sort_keys=True) + "\n"
    if len(argv) > 1:
        Path(argv[1]).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

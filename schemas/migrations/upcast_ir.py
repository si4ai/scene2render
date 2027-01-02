"""Upcast older Scene IR documents to v0.1 or v0.2.

Usage: python schemas/migrations/upcast_ir.py INPUT.json [OUTPUT.json] [--to 0.1|0.2]

Rules:
- A document with no schema_version, or "0.0", is treated as the pre-release
  draft: "id" becomes "scene_id", and a missing frame becomes the canonical
  right-handed Y-up meters/seconds frame with a drift tag. It upcasts to
  "0.1" unless --to 0.2 is given.
- "0.1" upcasts to "0.2" by adding a normalized "timing" block
  (shutter_angle_deg 180.0, beat_markers []) and keeping every other field.
  --to 0.1 leaves a "0.1" document unchanged.
- "0.2" passes through unchanged.
- Any other version is refused.

The migration logic lives in scene2render.ir.migrations.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from scene2render.ir.migrations import CURRENT, UpcastError, upcast  # noqa: E402

__all__ = ["CURRENT", "UpcastError", "upcast", "main"]


def main(argv: list[str]) -> int:
    target = None
    args = list(argv)
    if "--to" in args:
        i = args.index("--to")
        if i + 1 >= len(args):
            print(__doc__, file=sys.stderr)
            return 2
        target = args[i + 1]
        del args[i : i + 2]
    if not args:
        print(__doc__, file=sys.stderr)
        return 2
    doc = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    try:
        out = upcast(doc, target=target)
    except UpcastError as exc:
        print(f"upcast_ir: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(out, indent=2, sort_keys=True) + "\n"
    if len(args) > 1:
        Path(args[1]).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

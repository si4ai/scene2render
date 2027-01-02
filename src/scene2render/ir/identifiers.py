"""Portable identifiers and containment checks for rendered output."""

from __future__ import annotations

import os
import re
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scene2render.errors import Scene2RenderError

if TYPE_CHECKING:
    from scene2render.ir.models import SceneIR

_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(10)),
    *(f"LPT{i}" for i in range(10)),
}


def validate_identifier(value: Any, what: str) -> str:
    if (
        not isinstance(value, str)
        or _ID.fullmatch(value) is None
        or ".." in value
        or value.endswith(".")
        or value.split(".", 1)[0].upper() in _RESERVED
    ):
        raise Scene2RenderError(
            f"unsafe {what}: {value!r}; use 1-128 ASCII letters, digits, '_', '-', or '.', "
            "start with a letter, digit, or '_', and avoid '..', trailing dots, and reserved device names"
        )
    return value


def validate_scene_identifiers(scene: SceneIR) -> None:
    validate_identifier(scene.scene_id, "scene_id")
    for shot in scene.shots:
        validate_identifier(shot.id, "shot id")
    for actor in scene.actors:
        validate_identifier(actor.id, "actor id")
        validate_identifier(actor.hull.id, "actor hull id")
    for hull in scene.hulls:
        validate_identifier(hull.id, "prop id")


def _check_entry(root: Path, path: Path, resolved_root: Path) -> os.stat_result:
    info = path.lstat()
    resolved = path.resolve()
    # Windows junctions and other reparse points can also redirect writes.
    linked = stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)
    if (
        linked
        or (resolved != resolved_root and resolved_root not in resolved.parents)
        or (stat.S_ISREG(info.st_mode) and info.st_nlink > 1)
    ):
        raise Scene2RenderError(f"unsafe output path: {path.relative_to(root).as_posix()!r}")
    return info


def check_output_tree(root: Path, *, allow_root_link: bool = False) -> None:
    """Reject existing links in an output tree before writing any files."""
    root = Path(root)
    if not os.path.lexists(root):
        return
    try:
        resolved_root = root.resolve()
        if allow_root_link:
            is_dir = root.is_dir()
        else:
            is_dir = stat.S_ISDIR(_check_entry(root, root, resolved_root).st_mode)
        if not is_dir:
            raise Scene2RenderError("output path is not a directory")
        pending = [root]
        while pending:
            directory = pending.pop()
            with os.scandir(directory) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    info = _check_entry(root, path, resolved_root)
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(path)
                    elif not stat.S_ISREG(info.st_mode):
                        raise Scene2RenderError(f"unsafe output path: {path.relative_to(root).as_posix()!r}")
    except RuntimeError as exc:  # symlink loop on some Python versions
        raise Scene2RenderError("unsafe output path: cannot resolve link") from exc


def check_bundle_output(scene: SceneIR, out_dir: Path, target: str) -> None:
    validate_scene_identifiers(scene)
    out_dir = Path(out_dir)
    bundle = out_dir / (scene.scene_id + "." + target + ".bundle")
    if os.path.lexists(bundle):
        check_output_tree(bundle)
        if bundle.resolve().parent != out_dir.resolve():
            raise Scene2RenderError("bundle path escapes the output directory")

"""output render settings: frame rate and screen size.

Defaults are 24 fps and 320x180 (16:9), the sizes every earlier bundle used.
A scene may set render: {fps, aspect, width, height} or render.size (WxH).
scene2render export accepts --fps, --aspect, and --size WxH, which override the scene.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from scene2render.errors import Scene2RenderError

DEFAULT_FPS = 24.0
DEFAULT_WIDTH = 320
DEFAULT_HEIGHT = 180
LONG_SIDE = 320

ASPECT_PRESETS: dict[str, float] = {
    "16:9": 16.0 / 9.0,
    "5:2": 5.0 / 2.0,
    "9:16": 9.0 / 16.0,
    "4:3": 4.0 / 3.0,
    "1:1": 1.0,
    "2.39:1": 2.39,
    "21:9": 21.0 / 9.0,
}

_SIZE = re.compile(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$")


@dataclass
class RenderSettings:
    fps: float = DEFAULT_FPS
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    aspect: float = DEFAULT_WIDTH / DEFAULT_HEIGHT
    aspect_label: str = "16:9"
    size_configured: bool = False
    fps_configured: bool = False

    @property
    def is_default(self) -> bool:
        return (
            self.width == DEFAULT_WIDTH
            and self.height == DEFAULT_HEIGHT
            and float(self.fps) == DEFAULT_FPS
        )

    def to_dict(self) -> dict[str, Any]:
        fps: float | int = int(self.fps) if float(self.fps).is_integer() else float(self.fps)
        return {
            "fps": fps,
            "width": int(self.width),
            "height": int(self.height),
            "aspect": self.aspect_label,
        }


def parse_size(value: Any) -> tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        w, h = value
    elif isinstance(value, dict) and "width" in value and "height" in value:
        w, h = value["width"], value["height"]
    elif isinstance(value, str):
        m = _SIZE.match(value)
        if not m:
            raise Scene2RenderError(f"size must look like WxH, got {value!r}")
        w, h = m.group(1), m.group(2)
    else:
        raise Scene2RenderError("size must look like WxH")
    try:
        wi, hi = int(w), int(h)
    except (TypeError, ValueError) as exc:
        raise Scene2RenderError("size must be whole pixels") from exc
    if wi <= 0 or hi <= 0:
        raise Scene2RenderError("size must be positive")
    if wi > 16384 or hi > 16384:
        raise Scene2RenderError("size is too large")
    return wi, hi


def parse_aspect(value: Any) -> tuple[float, str]:
    if isinstance(value, bool):
        raise Scene2RenderError("aspect must be a ratio such as 16:9")
    if isinstance(value, (int, float)):
        ratio = float(value)
        if ratio <= 0:
            raise Scene2RenderError("aspect must be positive")
        return ratio, f"{ratio:g}:1"
    if not isinstance(value, str):
        raise Scene2RenderError("aspect must be a ratio such as 16:9")
    label = value.strip().lower().replace(" ", "")
    if label in ASPECT_PRESETS:
        return ASPECT_PRESETS[label], label
    if ":" in label:
        a, _, b = label.partition(":")
        try:
            ratio = float(a) / float(b)
        except (ValueError, ZeroDivisionError) as exc:
            raise Scene2RenderError(f"unknown aspect {value!r}") from exc
        if ratio <= 0:
            raise Scene2RenderError("aspect must be positive")
        return ratio, label
    try:
        ratio = float(label)
    except ValueError as exc:
        raise Scene2RenderError(f"unknown aspect {value!r}") from exc
    if ratio <= 0:
        raise Scene2RenderError("aspect must be positive")
    return ratio, f"{ratio:g}:1"


def parse_fps(value: Any) -> float:
    try:
        fps = float(value)
    except (TypeError, ValueError) as exc:
        raise Scene2RenderError("fps must be a number") from exc
    if fps <= 0 or fps > 240:
        raise Scene2RenderError("fps must be greater than 0 and at most 240")
    return fps


def size_for_aspect(ratio: float) -> tuple[int, int]:
    """pixel size for an aspect when no explicit size is given. longer side is 320."""
    if ratio >= 1.0:
        return LONG_SIDE, max(1, int(round(LONG_SIDE / ratio)))
    return max(1, int(round(LONG_SIDE * ratio))), LONG_SIDE


def _label_for(width: int, height: int, given: str | None) -> str:
    if given:
        return given
    for name, ratio in ASPECT_PRESETS.items():
        if abs(width / height - ratio) < 0.01:
            return name
    return f"{width}:{height}"


def resolve_render(
    block: Any = None,
    *,
    fps: Any = None,
    aspect: Any = None,
    size: Any = None,
    width: Any = None,
    height: Any = None,
) -> RenderSettings:
    """resolve a scene render block plus optional CLI overrides (CLI wins)."""
    scene_fps = None
    scene_aspect = None
    scene_size = None
    scene_w = None
    scene_h = None
    if block is not None:
        if not isinstance(block, dict):
            raise Scene2RenderError("render must be a mapping")
        scene_fps = block.get("fps")
        scene_aspect = block.get("aspect")
        scene_size = block.get("size")
        scene_w = block.get("width")
        scene_h = block.get("height")

    use_fps = fps if fps is not None else scene_fps
    use_aspect = aspect if aspect is not None else scene_aspect
    use_size = size if size is not None else scene_size
    use_w = width if width is not None else scene_w
    use_h = height if height is not None else scene_h
    if size is not None:
        use_w = None
        use_h = None
    if width is not None or height is not None:
        use_size = None

    out_fps = DEFAULT_FPS if use_fps is None else parse_fps(use_fps)
    ratio = None
    label = None
    if use_aspect is not None:
        ratio, label = parse_aspect(use_aspect)

    explicit_size = use_size is not None or use_w is not None or use_h is not None
    if use_size is not None:
        w, h = parse_size(use_size)
    else:
        w = int(use_w) if use_w is not None else None
        h = int(use_h) if use_h is not None else None
        if (w is not None and w <= 0) or (h is not None and h <= 0):
            raise Scene2RenderError("width and height must be positive")
        if w is not None and h is not None:
            pass
        elif ratio is not None and w is not None:
            h = max(1, int(round(w / ratio)))
        elif ratio is not None and h is not None:
            w = max(1, int(round(h * ratio)))
        elif ratio is not None:
            w, h = size_for_aspect(ratio)
        elif w is not None:
            h = max(1, int(round(w * DEFAULT_HEIGHT / DEFAULT_WIDTH)))
        elif h is not None:
            w = max(1, int(round(h * DEFAULT_WIDTH / DEFAULT_HEIGHT)))
        else:
            w, h = DEFAULT_WIDTH, DEFAULT_HEIGHT

    if ratio is None:
        ratio = w / h
    configured = explicit_size or use_aspect is not None
    return RenderSettings(
        fps=out_fps,
        width=int(w),
        height=int(h),
        aspect=float(ratio),
        aspect_label=_label_for(int(w), int(h), label),
        size_configured=configured,
        fps_configured=use_fps is not None,
    )


def _retime_dialogue(scene, fps: float) -> None:
    changes = []
    for line in scene.all_dialogue():
        start = line.start_frame if line.start_s is None else int(round(line.start_s * fps))
        if line.end_s is not None:
            end = int(round(line.end_s * fps))
        elif line.default_end:
            end = start + int(round(fps))
        else:
            end = line.end_frame
        if start < 0 or end < start:
            raise Scene2RenderError(f"dialogue frame range invalid at {fps:g} fps: {start}..{end}")
        changes.append((line, start, end))
    for line, start, end in changes:
        line.start_frame = start
        line.end_frame = end


def apply_cli_overrides(scene, *, fps=None, aspect=None, size=None) -> None:
    """override a scene's render settings from CLI flags, in place."""
    if fps is None and aspect is None and size is None:
        return
    if fps is not None:
        _retime_dialogue(scene, parse_fps(fps))
    current = scene.render
    if aspect is None and size is None:
        current.fps = parse_fps(fps)
        current.fps_configured = True
        return
    block: dict[str, Any] = {"fps": current.fps}
    # An aspect override recomputes the pixel size unless a size is also given.
    if aspect is None:
        block["width"] = current.width
        block["height"] = current.height
    if current.size_configured and aspect is None and size is None:
        block["aspect"] = current.aspect_label
    scene.render = resolve_render(block, fps=fps, aspect=aspect, size=size)
    if scene.render.size_configured:
        for shot in scene.shots:
            shot.camera.aspect = scene.render.width / scene.render.height

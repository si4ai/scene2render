"""Image format (.png/.jpeg) and video (.mov/.mp4 via ffmpeg) helpers."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from PIL import Image

from scene2render.errors import Scene2RenderError

IMAGE_FORMATS = ("png", "jpeg")
VIDEO_FORMATS = ("none", "mov", "mp4")


def save_image(image: Image.Image, path_stem: Path, image_format: str = "png") -> Path:
    fmt = image_format.strip().lower()
    if fmt not in IMAGE_FORMATS:
        raise Scene2RenderError(f"unsupported image format {image_format!r}; choose png or jpeg")
    if fmt == "jpeg":
        out = Path(f"{path_stem}.jpg")
        image.convert("RGB").save(out, format="JPEG", quality=92, optimize=False)
        return out
    out = Path(f"{path_stem}.png")
    image.save(out, format="PNG")
    return out


def encode_video(frame_paths: list[Path], out_path: Path, fps: float, video_format: str) -> Path:
    vfmt = video_format.strip().lower()
    if vfmt not in {"mov", "mp4"}:
        raise Scene2RenderError(f"unsupported video format {video_format!r}; choose mov or mp4")
    if not frame_paths:
        raise Scene2RenderError("cannot encode video without frames")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise Scene2RenderError("ffmpeg is required for --video mov|mp4 output; install ffmpeg and retry")

    out_path = out_path.with_suffix(f".{vfmt}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    concat_file = out_path.parent / f".{out_path.stem}_concat.txt"
    duration = 1.0 / max(float(fps), 1e-3)
    lines = []
    for fp in frame_paths:
        lines.append(f"file '{fp.resolve().as_posix()}'")
        lines.append(f"duration {duration:.6f}")
    lines.append(f"file '{frame_paths[-1].resolve().as_posix()}'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-r",
        f"{fps:g}",
        "-frames:v",
        str(len(frame_paths)),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    finally:
        if concat_file.exists():
            concat_file.unlink()
    if proc.returncode != 0 or not out_path.is_file():
        raise Scene2RenderError(f"ffmpeg video encoding failed: {proc.stderr.strip() or proc.returncode}")
    return out_path

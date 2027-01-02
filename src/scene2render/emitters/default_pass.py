"""Built-in deterministic CPU 4D (3D + time) animatronic proxy renderer."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scene2render.compute import CpuBackend
from scene2render.emitters.mannequin_3d import render_frame_4d
from scene2render.emitters.media import encode_video, save_image
from scene2render.interfaces import ComputeBackend, SpatialEmitter
from scene2render.ir.identifiers import check_output_tree, validate_scene_identifiers
from scene2render.ir.models import SceneIR, Shot
from scene2render.ir.visibility import camera_basis

WIDTH = 320
HEIGHT = 180
BG = (18, 18, 22)


def instance_color(instance_id: str) -> tuple[int, int, int]:
    digest = hashlib.sha256(instance_id.encode("utf-8")).digest()
    return (64 + digest[0] % 160, 64 + digest[1] % 160, 64 + digest[2] % 160)


def _rays(shot: Shot, width: int, height: int):
    basis = camera_basis(shot.camera)
    xs = (np.arange(width) + 0.5) / width
    ys = (np.arange(height) + 0.5) / height
    ndc_x = (xs * 2.0 - 1.0) * basis.tan_x
    ndc_y = (1.0 - ys * 2.0) * basis.tan_y
    gx, gy = np.meshgrid(ndc_x, ndc_y)
    right = np.array(basis.right)
    up = np.array(basis.up)
    fwd = np.array(basis.forward)
    dirs = gx[..., None] * right + gy[..., None] * up + fwd
    dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
    origin = np.array(basis.position, dtype=float)
    return basis, origin, dirs


def _hit_aabb(origin: np.ndarray, dirs: np.ndarray, lo, hi):
    tmin = np.zeros(dirs.shape[:2])
    tmax = np.full(dirs.shape[:2], np.inf)
    for i in range(3):
        d = dirs[..., i]
        o = origin[i]
        parallel = np.abs(d) < 1e-12
        safe = np.where(parallel, 1.0, d)
        t1 = (lo[i] - o) / safe
        t2 = (hi[i] - o) / safe
        t_near = np.minimum(t1, t2)
        t_far = np.maximum(t1, t2)
        inside = (o >= lo[i]) & (o <= hi[i])
        t_near = np.where(parallel, np.where(inside, -np.inf, np.inf), t_near)
        t_far = np.where(parallel, np.where(inside, np.inf, -np.inf), t_far)
        tmin = np.maximum(tmin, t_near)
        tmax = np.minimum(tmax, t_far)
    hit = (tmax >= tmin) & (tmax >= 0) & np.isfinite(tmin)
    t = np.where(tmin > 0, tmin, tmax)
    return hit & (t > 0), t


def _normal_at(point: np.ndarray, lo, hi) -> np.ndarray:
    dist = np.stack([
        np.abs(point[..., 0] - lo[0]), np.abs(point[..., 0] - hi[0]),
        np.abs(point[..., 1] - lo[1]), np.abs(point[..., 1] - hi[1]),
        np.abs(point[..., 2] - lo[2]), np.abs(point[..., 2] - hi[2]),
    ], axis=-1)
    face = np.argmin(dist, axis=-1)
    normals = np.array([
        [-1, 0, 0], [1, 0, 0],
        [0, -1, 0], [0, 1, 0],
        [0, 0, -1], [0, 0, 1],
    ], dtype=float)
    return normals[face]


def shot_frame_count(scene: SceneIR, shot: Shot) -> int:
    """Return total frame count for a 4D shot (1 for static shots with no beats)."""
    has_4d = shot.has_motion or bool(scene.all_interactions(shot)) or bool(scene.all_dialogue(shot))
    if not has_4d:
        return 1
    max_end = int(round(max(shot.duration_s, 1.0 / scene.render.fps) * scene.render.fps))
    if shot.keyframes:
        max_end = max(max_end, shot.keyframes[-1].frame + 1)
    for inter in scene.all_interactions(shot):
        max_end = max(max_end, inter.end_frame + 1)
    for line in scene.all_dialogue(shot):
        max_end = max(max_end, line.end_frame + 1)
    return max(1, max_end)


class DefaultPassEmitter(SpatialEmitter):
    name = "default_pass"

    def __init__(self, backend: ComputeBackend | None = None, width: int = WIDTH, height: int = HEIGHT) -> None:
        self.backend = backend or CpuBackend()
        self.width = width
        self.height = height

    def _output_size(self, scene: SceneIR) -> tuple[int, int]:
        render = getattr(scene, "render", None)
        if render is None:
            return self.width, self.height
        return int(render.width), int(render.height)

    def render_shot(self, scene: SceneIR, shot: Shot, frame_idx: int = 0) -> dict[str, Image.Image]:
        w, h = self._output_size(scene)
        total = shot_frame_count(scene, shot)
        return render_frame_4d(
            scene,
            shot,
            w,
            h,
            frame_idx=frame_idx,
            total_frames=total,
            instance_color_fn=instance_color,
            bg_id=BG,
        )

    def emit(
        self,
        scene: SceneIR,
        out_dir: Path,
        *,
        image_format: str = "png",
        video_format: str = "none",
    ) -> list[Path]:
        out_dir = Path(out_dir)
        validate_scene_identifiers(scene)
        check_output_tree(out_dir, allow_root_link=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        tiles: list[Image.Image] = []
        tile_labels: list[str] = []
        seq_frames: list[Path] = []

        for shot in scene.shots:
            total = shot_frame_count(scene, shot)
            passes = self.render_shot(scene, shot, frame_idx=0)
            for name, image in passes.items():
                if name == "overlay":
                    path = save_image(image, out_dir / f"{shot.id}.{name}", image_format)
                    written.append(path)
                    if image_format != "png":
                        png_path = out_dir / f"{shot.id}.{name}.png"
                        image.save(png_path, format="PNG")
                        written.append(png_path)
                else:
                    path = out_dir / f"{shot.id}.{name}.png"
                    image.save(path, format="PNG")
                    written.append(path)

            if total > 1 or video_format in {"mov", "mp4"}:
                frames_dir = out_dir / "frames"
                frames_dir.mkdir(parents=True, exist_ok=True)
                n_render = total
                sample_indices = sorted({0, n_render // 2, n_render - 1})
                for fidx in range(n_render):
                    fp_passes = passes if fidx == 0 else self.render_shot(scene, shot, frame_idx=fidx)
                    fpath = save_image(fp_passes["overlay"], frames_dir / f"{shot.id}_f{fidx:04d}", image_format)
                    written.append(fpath)
                    seq_frames.append(fpath)
                    if fidx in sample_indices:
                        tiles.append(fp_passes["overlay"])
                        tile_labels.append(f"{shot.id} f{fidx:04d}")
            else:
                tiles.append(passes["overlay"])
                tile_labels.append(shot.id)

        sheet = self.contact_sheet(scene, tiles, labels=tile_labels)
        sheet_path = save_image(sheet, out_dir / "contact_sheet", image_format)
        written.append(sheet_path)
        if image_format != "png":
            sheet_png = out_dir / "contact_sheet.png"
            sheet.save(sheet_png, format="PNG")
            written.append(sheet_png)

        if video_format in {"mov", "mp4"}:
            vid_path = encode_video(seq_frames, out_dir / "animatic", scene.render.fps, video_format)
            written.append(vid_path)
        return written

    def contact_sheet(
        self,
        scene: SceneIR,
        tiles: list[Image.Image],
        labels: list[str] | None = None,
    ) -> Image.Image:
        n = max(len(tiles), 1)
        cols = min(n, 3)
        tile_w, tile_h = self._output_size(scene)
        rows = (n + cols - 1) // cols
        label_h = 16
        sheet = Image.new("RGB", (cols * tile_w, rows * (tile_h + label_h)), (14, 16, 20))
        draw = ImageDraw.Draw(sheet)
        for i, tile in enumerate(tiles):
            r, c = divmod(i, cols)
            x = c * tile_w
            y = r * (tile_h + label_h)
            sheet.paste(tile, (x, y))
            label = labels[i] if labels and i < len(labels) else scene.shots[min(i, len(scene.shots) - 1)].id
            draw.text((x + 4, y + tile_h + 2), f"{i + 1} {label}", fill=(230, 234, 240))
        return sheet

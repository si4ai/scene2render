"""Built-in deterministic CPU animatronic proxy renderer."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scene2render.compute import CpuBackend
from scene2render.interfaces import ComputeBackend, SpatialEmitter
from scene2render.ir.models import Hull, SceneIR, Shot
from scene2render.ir.visibility import camera_basis, project, ray_aabb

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

    def render_shot(self, scene: SceneIR, shot: Shot) -> dict[str, Image.Image]:
        w, h = self._output_size(scene)
        basis, origin, dirs = _rays(shot, w, h)
        hulls = scene.all_hulls()
        best_t = np.full((h, w), np.inf)
        best_i = np.full((h, w), -1, dtype=int)
        for i, hull in enumerate(hulls):
            lo, hi = hull.bounds()
            hit, t = _hit_aabb(origin, dirs, lo, hi)
            closer = hit & (t < best_t)
            best_t = np.where(closer, t, best_t)
            best_i = np.where(closer, i, best_i)

        ids = np.zeros((h, w, 3), dtype=np.uint8)
        ids[:] = BG
        depth = np.zeros((h, w), dtype=np.uint8)
        normals = np.zeros((h, w, 3), dtype=np.uint8)
        normals[:] = (128, 128, 255)
        hit_any = best_i >= 0
        if hit_any.any():
            finite = best_t[hit_any]
            dmin, dmax = float(finite.min()), float(finite.max())
            span = max(dmax - dmin, 1e-6)
            norm_d = np.zeros((h, w))
            norm_d[hit_any] = 1.0 - (best_t[hit_any] - dmin) / span
            depth[hit_any] = np.clip(norm_d[hit_any] * 255.0, 0, 255).astype(np.uint8)
        points = origin + dirs * np.where(hit_any, best_t, 0.0)[..., None]
        for i, hull in enumerate(hulls):
            mask = best_i == i
            if not mask.any():
                continue
            ids[mask] = instance_color(hull.id)
            lo, hi = hull.bounds()
            n = _normal_at(points, lo, hi)
            enc = np.clip((n * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
            normals[mask] = enc[mask]

        overlay = Image.fromarray(ids, "RGB")
        draw = ImageDraw.Draw(overlay)
        self._draw_axis(draw, scene, shot, basis, w, h)
        self._draw_gaze(draw, scene, shot, basis, w, h)
        draw.rectangle([0, 0, w - 1, 12], fill=(0, 0, 0))
        draw.text((3, 1), f"{shot.id}  t=0.00s", fill=(240, 240, 240))
        return {
            "id": Image.fromarray(ids, "RGB"),
            "depth": Image.fromarray(depth, "L"),
            "normal": Image.fromarray(normals, "RGB"),
            "overlay": overlay,
        }

    def _draw_axis(self, draw, scene: SceneIR, shot: Shot, basis, w: int | None = None, h: int | None = None) -> None:
        pair = scene.axis_subjects
        if pair is None and len(scene.actors) >= 2:
            pair = (scene.actors[0].id, scene.actors[1].id)
        if not pair:
            return
        a = scene.actor(pair[0])
        b = scene.actor(pair[1])
        if not a or not b:
            return
        pa = project(basis, a.hull.transform.position)
        pb = project(basis, b.hull.transform.position)
        if pa and pb:
            draw.line(
                [(pa[0] * (w or self.width), pa[1] * (h or self.height)), (pb[0] * (w or self.width), pb[1] * (h or self.height))],
                fill=(255, 210, 40),
                width=1,
            )

    def _draw_gaze(self, draw, scene: SceneIR, shot: Shot, basis, w: int | None = None, h: int | None = None) -> None:
        for actor in scene.actors:
            if actor.gaze is None:
                continue
            eye = actor.eye()
            tip = (eye[0] + actor.gaze[0] * 0.8, eye[1] + actor.gaze[1] * 0.8, eye[2] + actor.gaze[2] * 0.8)
            p0 = project(basis, eye)
            p1 = project(basis, tip)
            if p0 and p1:
                draw.line(
                    [(p0[0] * (w or self.width), p0[1] * (h or self.height)), (p1[0] * (w or self.width), p1[1] * (h or self.height))],
                    fill=(80, 220, 255),
                    width=2,
                )

    def emit(self, scene: SceneIR, out_dir: Path) -> list[Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        tiles: list[Image.Image] = []
        for shot in scene.shots:
            passes = self.render_shot(scene, shot)
            for name, image in passes.items():
                path = out_dir / f"{shot.id}.{name}.png"
                image.save(path, format="PNG")
                written.append(path)
            tiles.append(passes["overlay"])
        sheet = self.contact_sheet(scene, tiles)
        sheet_path = out_dir / "contact_sheet.png"
        sheet.save(sheet_path, format="PNG")
        written.append(sheet_path)
        return written

    def contact_sheet(self, scene: SceneIR, tiles: list[Image.Image]) -> Image.Image:
        n = max(len(tiles), 1)
        cols = min(n, 3)
        tile_w, tile_h = self._output_size(scene)
        rows = (n + cols - 1) // cols
        label_h = 14
        sheet = Image.new("RGB", (cols * tile_w, rows * (tile_h + label_h)), (8, 8, 10))
        draw = ImageDraw.Draw(sheet)
        for i, tile in enumerate(tiles):
            r, c = divmod(i, cols)
            x = c * tile_w
            y = r * (tile_h + label_h)
            sheet.paste(tile, (x, y))
            shot = scene.shots[i]
            draw.text((x + 3, y + tile_h + 1), f"{i + 1} {shot.id}", fill=(230, 230, 230))
        return sheet

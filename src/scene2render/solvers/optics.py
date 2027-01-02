"""thin-lens optics: circle-of-confusion maps from metric depth."""

from __future__ import annotations

import math

import numpy as np

from scene2render.emitters.default_pass import _hit_aabb, _rays
from scene2render.ir.models import Optics, SceneIR, Shot
from scene2render.ir.visibility import camera_basis

DEFAULT_SENSOR_WIDTH_MM = 36.0
DEFAULT_F_STOP = 8.0


def focal_length_from_fov(fov_y_deg: float, aspect: float, sensor_width_mm: float = DEFAULT_SENSOR_WIDTH_MM) -> float:
    """focal length in mm for a vertical field of view on a horizontal sensor."""
    tan_y = math.tan(math.radians(fov_y_deg) / 2.0)
    tan_x = tan_y * aspect
    return (sensor_width_mm / 2.0) / (tan_x if tan_x > 0 else 1e-9)


def circle_of_confusion_mm(depth_m, focal_length_mm: float, f_stop: float, focus_distance_m: float) -> np.ndarray:
    """thin-lens CoC diameter in mm: c = f^2 |S - z| / (N z (S - f)).

    f is the focal length, N the f-stop, S the focus distance, z the subject
    distance, all converted to millimeters. zero at the focus plane.
    """
    z = np.asarray(depth_m, dtype=np.float64) * 1000.0
    f = float(focal_length_mm)
    s = float(focus_distance_m) * 1000.0
    n = float(f_stop)
    if f <= 0 or n <= 0 or s <= f:
        raise ValueError("focal length, f-stop, and focus distance must be positive, with focus beyond the focal length")
    z = np.maximum(z, 1e-6)
    c = (f * f) * np.abs(s - z) / (n * z * (s - f))
    return c


def compute_coc_map(
    depth,
    focal_length_mm: float,
    f_stop: float,
    focus_distance_m: float,
    sensor_width_mm: float = DEFAULT_SENSOR_WIDTH_MM,
) -> np.ndarray:
    """circle-of-confusion diameter in pixels for a metric depth map [H, W] in meters.

    depth holds camera-axis distance in meters; values <= 0 are treated as
    the far background at the largest finite depth (or the focus distance
    when nothing is finite). the result is float32 [H, W], in pixels of an
    image whose width spans sensor_width_mm.
    """
    d = np.asarray(depth, dtype=np.float64)
    if d.ndim != 2:
        raise ValueError("depth must be a 2D array")
    finite = d > 0
    if finite.any():
        far = float(d[finite].max())
    else:
        far = float(focus_distance_m)
    z = np.where(finite, d, far)
    coc_mm = circle_of_confusion_mm(z, focal_length_mm, f_stop, focus_distance_m)
    width = d.shape[1]
    coc_px = coc_mm / float(sensor_width_mm) * width
    return coc_px.astype(np.float32)


def metric_depth(scene: SceneIR, shot: Shot, width: int = 320, height: int = 180) -> np.ndarray:
    """camera-axis distance in meters to the nearest hull per pixel; 0 is background."""
    basis, origin, dirs = _rays(shot, width, height)
    best_t = np.full((height, width), np.inf)
    hit_any = np.zeros((height, width), dtype=bool)
    for hull in scene.all_hulls():
        lo, hi = hull.bounds()
        hit, t = _hit_aabb(origin, dirs, lo, hi)
        closer = hit & (t < best_t)
        best_t = np.where(closer, t, best_t)
        hit_any |= hit
    fwd = np.array(basis.forward, dtype=float)
    cos = dirs @ fwd
    z = np.where(hit_any, best_t * cos, 0.0)
    return np.maximum(z, 0.0).astype(np.float32)


def resolve_optics(
    shot: Shot,
    focus_distance: float | None = None,
    f_stop: float | None = None,
) -> dict[str, float | str | None]:
    """effective thin-lens parameters for a shot, with documented defaults."""
    cam = shot.camera
    o: Optics | None = cam.optics
    sensor = o.sensor_width_mm if o is not None and o.sensor_width_mm else DEFAULT_SENSOR_WIDTH_MM
    if o is not None and o.focal_length_mm:
        focal = o.focal_length_mm
    else:
        focal = focal_length_from_fov(cam.fov_y_deg, cam.aspect, sensor)
    focus = focus_distance
    if focus is None and o is not None:
        focus = o.focus_distance_m
    if focus is None:
        focus = math.dist(cam.position, cam.look_at)
    stop = f_stop
    if stop is None and o is not None:
        stop = o.f_stop
    if stop is None:
        stop = DEFAULT_F_STOP
    return {
        "focal_length_mm": float(focal),
        "sensor_width_mm": float(sensor),
        "focus_distance_m": float(focus),
        "f_stop": float(stop),
        "lens_model": (o.lens_model if o is not None and o.lens_model else "thin_lens"),
    }


def has_thin_lens(shot: Shot) -> bool:
    """true when the shot names thin-lens parameters on the camera or a keyframe."""
    o = shot.camera.optics
    if o is not None and (o.focus_distance_m is not None or o.f_stop is not None or o.focal_length_mm is not None):
        return True
    return any(k.focus_distance is not None or k.f_stop is not None for k in shot.keyframes)


def shot_coc_map(scene: SceneIR, shot: Shot, width: int, height: int, focus_distance=None, f_stop=None) -> np.ndarray:
    p = resolve_optics(shot, focus_distance, f_stop)
    depth = metric_depth(scene, shot, width, height)
    focus = float(p["focus_distance_m"])
    focal = float(p["focal_length_mm"])
    if focus <= focal / 1000.0:
        focus = focal / 1000.0 + 1e-3
    return compute_coc_map(depth, focal, float(p["f_stop"]), focus, float(p["sensor_width_mm"]))

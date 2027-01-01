"""Projection, frustum tests, occlusion ordering, and visible face side."""

from __future__ import annotations

import math
from dataclasses import dataclass

from scene2render.ir.models import Camera, Hull, Vec3


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norm(a: Vec3) -> Vec3:
    n = math.sqrt(_dot(a, a))
    if n < 1e-12:
        return (0.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


@dataclass(frozen=True)
class CameraBasis:
    position: Vec3
    right: Vec3
    up: Vec3
    forward: Vec3
    tan_x: float
    tan_y: float
    near: float
    far: float


def camera_basis(camera: Camera) -> CameraBasis:
    forward = _norm(_sub(camera.look_at, camera.position))
    if forward == (0.0, 0.0, 0.0):
        forward = (0.0, 0.0, -1.0)
    world_up = (0.0, 1.0, 0.0)
    right = _cross(forward, world_up)
    if _dot(right, right) < 1e-12:
        right = (1.0, 0.0, 0.0)
    right = _norm(right)
    up = _norm(_cross(right, forward))
    if abs(camera.roll_deg) > 1e-9:
        r = math.radians(camera.roll_deg)
        c, s = math.cos(r), math.sin(r)
        right, up = (
            (right[0] * c + up[0] * s, right[1] * c + up[1] * s, right[2] * c + up[2] * s),
            (up[0] * c - right[0] * s, up[1] * c - right[1] * s, up[2] * c - right[2] * s),
        )
    tan_y = math.tan(math.radians(camera.fov_y_deg) / 2.0)
    return CameraBasis(camera.position, right, up, forward, tan_y * camera.aspect, tan_y, camera.near, camera.far)


def to_camera(basis: CameraBasis, point: Vec3) -> Vec3:
    d = _sub(point, basis.position)
    return (_dot(d, basis.right), _dot(d, basis.up), -_dot(d, basis.forward))


def project(basis: CameraBasis, point: Vec3) -> tuple[float, float, float] | None:
    """Image coordinates in 0..1 (x right, y down) and depth along the view axis.

    Returns None when the point is behind the camera.
    """
    cx, cy, cz = to_camera(basis, point)
    depth = -cz
    if depth <= 1e-9:
        return None
    sx = 0.5 + 0.5 * (cx / depth) / basis.tan_x
    sy = 0.5 - 0.5 * (cy / depth) / basis.tan_y
    return (sx, sy, depth)


def in_frustum(basis: CameraBasis, point: Vec3) -> bool:
    p = project(basis, point)
    if p is None:
        return False
    sx, sy, depth = p
    return 0.0 <= sx <= 1.0 and 0.0 <= sy <= 1.0 and basis.near <= depth <= basis.far


def ray_aabb(origin: Vec3, direction: Vec3, lo: Vec3, hi: Vec3) -> float | None:
    """Distance along direction to the box, or None. Direction need not be unit."""
    tmin, tmax = 0.0, math.inf
    for i in range(3):
        o, d = origin[i], direction[i]
        if abs(d) < 1e-12:
            if o < lo[i] or o > hi[i]:
                return None
            continue
        t1 = (lo[i] - o) / d
        t2 = (hi[i] - o) / d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return None
    return tmin


def occlusion_order(camera: Camera, hulls: list[Hull]) -> list[tuple[str, float]]:
    """Hull ids sorted near to far by center depth."""
    basis = camera_basis(camera)
    items = []
    for h in hulls:
        c = to_camera(basis, h.center())
        items.append((h.id, -c[2]))
    return sorted(items, key=lambda t: (t[1], t[0]))


def occluded_by(camera: Camera, target: Hull, hulls: list[Hull]) -> str | None:
    """Id of a nearer hull that blocks the ray from the camera to the target center."""
    center = target.center()
    direction = _sub(center, camera.position)
    dist = math.sqrt(_dot(direction, direction))
    if dist < 1e-9:
        return None
    best: tuple[float, str] | None = None
    for h in hulls:
        if h.id == target.id:
            continue
        lo, hi = h.bounds()
        t = ray_aabb(camera.position, direction, lo, hi)
        if t is None or t <= 1e-6:
            continue
        if t * dist < dist - 1e-6 and (best is None or t < best[0]):
            best = (t, h.id)
    return best[1] if best else None


def visible_face_side(facing: Vec3, actor_pos: Vec3, camera_pos: Vec3) -> str:
    """front, back, or side: which side of the actor faces the camera."""
    to_cam = _norm(_sub(camera_pos, actor_pos))
    f = _norm((facing[0], 0.0, facing[2]))
    d = _dot(f, (to_cam[0], 0.0, to_cam[2]))
    if d > 0.5:
        return "front"
    if d < -0.5:
        return "back"
    return "side"

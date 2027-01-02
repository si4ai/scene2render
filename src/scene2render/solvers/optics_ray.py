"""planar mirror reflections and clamped reflection ray paths.

Pure numpy. Conventions: right-handed, Y-up, meters. A mirror is a bounded
plane: a point on the plane, a unit normal facing the reflective side, and
in-plane half extents along two tangent axes.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from scene2render.ir.models import SceneIR, Vec3

MAX_INCIDENCE_DEG = 89.0
PLANE_EPS = 1e-9


def _v(p) -> np.ndarray:
    return np.asarray(p, dtype=np.float64)


def _t(a: np.ndarray) -> Vec3:
    return (float(a[0]), float(a[1]), float(a[2]))


def _unit(a: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(a))
    if n < 1e-15:
        raise ValueError("zero-length vector")
    return a / n


@dataclass(frozen=True)
class PlanarMirror:
    point: Vec3
    normal: Vec3
    half_width: float
    half_height: float
    up: Vec3 = (0.0, 1.0, 0.0)
    id: str = "mirror"

    def unit_normal(self) -> np.ndarray:
        return _unit(_v(self.normal))

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        n = self.unit_normal()
        up = _v(self.up)
        v = up - np.dot(up, n) * n
        if float(np.linalg.norm(v)) < 1e-9:
            up = np.array([0.0, 0.0, 1.0])
            v = up - np.dot(up, n) * n
        v = _unit(v)
        u = _unit(np.cross(v, n))
        return u, v

    def signed_distance(self, p: Vec3) -> float:
        return float(np.dot(_v(p) - _v(self.point), self.unit_normal()))

    def contains(self, p: Vec3, tolerance: float = 1e-9) -> bool:
        """true when p, projected onto the plane, lies inside the mirror bounds."""
        u, v = self.axes()
        d = _v(p) - _v(self.point)
        return abs(float(np.dot(d, u))) <= self.half_width + tolerance and abs(float(np.dot(d, v))) <= self.half_height + tolerance


def mirror_from_hull(hull) -> PlanarMirror:
    """planar mirror from a hull: the thin axis is the normal, facing +axis.

    The plane sits on the hull face on the +normal side. Bounds are the
    other two extents.
    """
    lo, hi = hull.bounds()
    ext = [hi[i] - lo[i] for i in range(3)]
    thin = min(range(3), key=lambda i: (ext[i], i))
    center = [(lo[i] + hi[i]) / 2.0 for i in range(3)]
    center[thin] = hi[thin]
    normal = [0.0, 0.0, 0.0]
    normal[thin] = 1.0
    others = [i for i in range(3) if i != thin]
    if thin == 1:
        half_w, half_h = ext[0] / 2.0, ext[2] / 2.0
        up = (0.0, 0.0, 1.0)
    else:
        half_w = ext[others[0]] / 2.0 if others[0] != 1 else ext[others[1]] / 2.0
        half_h = ext[1] / 2.0
        up = (0.0, 1.0, 0.0)
    return PlanarMirror(tuple(center), tuple(normal), half_w, half_h, up, hull.id)  # type: ignore[arg-type]


@dataclass(frozen=True)
class ReflectionHit:
    """result of tracing from an origin toward a point via the mirror."""

    hits_mirror: bool
    point: Vec3 | None
    incident_deg: float | None
    reflected_deg: float | None
    clamped: bool
    reflected_dir: Vec3 | None


class OpticsRaySolver(ABC):
    """reflection off planar surfaces."""

    name: str = "optics_ray"

    @abstractmethod
    def reflect(self, direction: Vec3, normal: Vec3) -> Vec3:
        """mirror a direction about a plane normal."""

    @abstractmethod
    def virtual_image(self, point: Vec3, mirror: PlanarMirror) -> Vec3:
        """the mirror image of a point behind the mirror plane."""

    @abstractmethod
    def trace_reflection(self, origin: Vec3, target: Vec3, mirror: PlanarMirror) -> ReflectionHit:
        """reflection point on the mirror for a path origin -> mirror -> target."""

    @abstractmethod
    def visible_in_mirror(self, camera: Vec3, subject: Vec3, mirror: PlanarMirror) -> bool:
        """true when the camera sees the subject reflected in the mirror."""


class PlanarOpticsRaySolver(OpticsRaySolver):
    """exact planar reflection.

    The reflection point is found with the virtual image: the straight line
    from the origin to the target's mirror image crosses the plane at the
    point where the angle of incidence equals the angle of reflection.
    Incidence angles above MAX_INCIDENCE_DEG are clamped.
    """

    name = "planar_optics_ray"

    def __init__(self, max_incidence_deg: float = MAX_INCIDENCE_DEG) -> None:
        self.max_incidence_deg = float(max_incidence_deg)

    def reflect(self, direction: Vec3, normal: Vec3) -> Vec3:
        d = _v(direction)
        n = _unit(_v(normal))
        return _t(d - 2.0 * float(np.dot(d, n)) * n)

    def virtual_image(self, point: Vec3, mirror: PlanarMirror) -> Vec3:
        n = mirror.unit_normal()
        p = _v(point)
        return _t(p - 2.0 * mirror.signed_distance(point) * n)

    @staticmethod
    def angle_to_normal_deg(direction: Vec3, normal: Vec3) -> float:
        d = _unit(_v(direction))
        n = _unit(_v(normal))
        c = min(max(abs(float(np.dot(d, n))), 0.0), 1.0)
        return math.degrees(math.acos(c))

    def trace_reflection(self, origin: Vec3, target: Vec3, mirror: PlanarMirror) -> ReflectionHit:
        o = _v(origin)
        virt = _v(self.virtual_image(target, mirror))
        n = mirror.unit_normal()
        p0 = _v(mirror.point)
        denom = float(np.dot(virt - o, n))
        if abs(denom) < PLANE_EPS:
            return ReflectionHit(False, None, None, None, False, None)
        t = float(np.dot(p0 - o, n)) / denom
        if t <= 0.0 or t >= 1.0:
            return ReflectionHit(False, None, None, None, False, None)
        hit = o + t * (virt - o)
        on_bounds = mirror.contains(_t(hit))
        incoming = _unit(hit - o)
        out_dir = _unit(_v(target) - hit) if float(np.linalg.norm(_v(target) - hit)) > PLANE_EPS else incoming
        inc = self.angle_to_normal_deg(_t(incoming), mirror.normal)
        clamped = inc > self.max_incidence_deg
        if clamped:
            inc = self.max_incidence_deg
        reflected = _v(self.reflect(_t(incoming), mirror.normal))
        refl_deg = inc if clamped else self.angle_to_normal_deg(_t(out_dir), mirror.normal)
        return ReflectionHit(on_bounds, _t(hit), inc, refl_deg, clamped, _t(_unit(reflected)))

    def visible_in_mirror(self, camera: Vec3, subject: Vec3, mirror: PlanarMirror) -> bool:
        if mirror.signed_distance(camera) <= PLANE_EPS or mirror.signed_distance(subject) <= PLANE_EPS:
            return False
        hit = self.trace_reflection(camera, subject, mirror)
        if not hit.hits_mirror or hit.point is None:
            return False
        return not hit.clamped and hit.incident_deg is not None

    def mirrors_in_scene(self, scene: SceneIR) -> list[PlanarMirror]:
        return [mirror_from_hull(h) for h in scene.hulls if h.kind == "mirror" or h.shape == "mirror"]

    def visibility_report(self, scene: SceneIR, shot) -> list[dict]:
        """for each mirror and subject, whether the shot camera sees the subject directly and in the mirror."""
        rows: list[dict] = []
        cam = shot.camera.position
        for mirror in self.mirrors_in_scene(scene):
            for actor in scene.actors:
                subject = actor.eye()
                hit = self.trace_reflection(cam, subject, mirror)
                rows.append(
                    {
                        "shot": shot.id,
                        "mirror": mirror.id,
                        "subject": actor.id,
                        "direct": mirror.signed_distance(subject) > PLANE_EPS,
                        "in_mirror": self.visible_in_mirror(cam, subject, mirror),
                        "reflection_point": None if hit.point is None else [round(c, 6) for c in hit.point],
                        "incident_deg": None if hit.incident_deg is None else round(hit.incident_deg, 6),
                        "reflected_deg": None if hit.reflected_deg is None else round(hit.reflected_deg, 6),
                    }
                )
        return rows

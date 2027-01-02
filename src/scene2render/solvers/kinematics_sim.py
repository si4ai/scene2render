"""lightweight deterministic kinematics: reach clamping, foot planting, non-penetration.

Pure numpy. No physics engine. The solver reads the Scene IR and returns a
posed copy plus diagnostic notes; it never writes back into the input.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from scene2render.ir.models import SceneIR, Vec3

# Arm reach from the shoulder, as a fraction of standing height.
REACH_RATIO = 0.44
# Shoulder height, as a fraction of standing height.
SHOULDER_RATIO = 0.82
GROUND_Y = 0.0
SEPARATION_ITERATIONS = 8


@dataclass(frozen=True)
class Body:
    """a vertical cylinder footprint used for XZ separation."""

    id: str
    position: Vec3
    radius: float
    movable: bool = True


class KinematicsSolver(ABC):
    """reach, foot-plant, and non-penetration for actors and props."""

    name: str = "kinematics"

    @abstractmethod
    def clamp_reach(self, shoulder: Vec3, target: Vec3, max_reach_m: float) -> tuple[Vec3, bool]:
        """return the target, pulled back onto the reach sphere when out of reach, and whether it was clamped."""

    @abstractmethod
    def plant_feet(self, position: Vec3, ground_y: float = GROUND_Y) -> Vec3:
        """return the position with its feet on the ground plane."""

    @abstractmethod
    def separate(self, bodies: list[Body], min_gap_m: float = 0.0) -> tuple[list[Body], list[dict]]:
        """push overlapping footprints apart in XZ and return the bodies and notes."""

    @abstractmethod
    def solve(self, scene: SceneIR) -> tuple[SceneIR, list[dict]]:
        """return a solved copy of the scene and diagnostic records."""


def max_reach_for_height(height_m: float, ratio: float = REACH_RATIO) -> float:
    return float(height_m) * float(ratio)


def _xz_radius(hull) -> float:
    lo, hi = hull.bounds()
    return max(hi[0] - lo[0], hi[2] - lo[2]) / 2.0


class DeterministicKinematicsSolver(KinematicsSolver):
    """fixed-order, fixed-iteration numpy solver with no randomness.

    - Reach: an interaction or dialogue target farther than max_reach_m from
      the actor's shoulder is pulled back along the shoulder-to-target line.
    - Foot plant: every actor's base is set to the ground plane (y = 0).
    - Non-penetration: actors and props whose XZ footprints overlap are
      pushed apart along the line between their centers. Static props and
      held props stay put; actors take the full correction when the other
      body cannot move. Pairs are visited in sorted id order.
    """

    name = "deterministic_kinematics"

    def __init__(self, reach_ratio: float = REACH_RATIO, iterations: int = SEPARATION_ITERATIONS) -> None:
        self.reach_ratio = float(reach_ratio)
        self.iterations = int(iterations)

    def clamp_reach(self, shoulder: Vec3, target: Vec3, max_reach_m: float) -> tuple[Vec3, bool]:
        s = np.asarray(shoulder, dtype=np.float64)
        t = np.asarray(target, dtype=np.float64)
        d = t - s
        dist = float(np.linalg.norm(d))
        if dist <= max_reach_m or dist == 0.0:
            return (float(t[0]), float(t[1]), float(t[2])), False
        c = s + d * (float(max_reach_m) / dist)
        return (float(c[0]), float(c[1]), float(c[2])), True

    def plant_feet(self, position: Vec3, ground_y: float = GROUND_Y) -> Vec3:
        return (float(position[0]), float(ground_y), float(position[2]))

    def separate(self, bodies: list[Body], min_gap_m: float = 0.0) -> tuple[list[Body], list[dict]]:
        pos = {b.id: np.array([b.position[0], b.position[2]], dtype=np.float64) for b in bodies}
        by_id = {b.id: b for b in bodies}
        ids = sorted(by_id)
        notes: list[dict] = []
        moved: set[str] = set()
        for _ in range(max(self.iterations, 1)):
            changed = False
            for i, a in enumerate(ids):
                for b in ids[i + 1 :]:
                    ba, bb = by_id[a], by_id[b]
                    if not ba.movable and not bb.movable:
                        continue
                    delta = pos[b] - pos[a]
                    dist = float(np.linalg.norm(delta))
                    need = ba.radius + bb.radius + float(min_gap_m)
                    if dist >= need - 1e-12:
                        continue
                    if dist < 1e-12:
                        direction = np.array([1.0, 0.0])
                    else:
                        direction = delta / dist
                    push = need - dist
                    if ba.movable and bb.movable:
                        pos[a] = pos[a] - direction * push / 2.0
                        pos[b] = pos[b] + direction * push / 2.0
                        moved.update((a, b))
                    elif ba.movable:
                        pos[a] = pos[a] - direction * push
                        moved.add(a)
                    else:
                        pos[b] = pos[b] + direction * push
                        moved.add(b)
                    changed = True
            if not changed:
                break
        out: list[Body] = []
        for b in bodies:
            p = pos[b.id]
            out.append(Body(b.id, (float(p[0]), float(b.position[1]), float(p[1])), b.radius, b.movable))
        for bid in sorted(moved):
            before = by_id[bid].position
            after = pos[bid]
            notes.append(
                {
                    "solver": self.name,
                    "code": "separated",
                    "id": bid,
                    "from": [round(before[0], 6), round(before[2], 6)],
                    "to": [round(float(after[0]), 6), round(float(after[1]), 6)],
                }
            )
        return out, notes

    def solve(self, scene: SceneIR) -> tuple[SceneIR, list[dict]]:
        out = copy.deepcopy(scene)
        notes: list[dict] = []

        for actor in out.actors:
            planted = self.plant_feet(actor.hull.transform.position)
            if planted != tuple(actor.hull.transform.position):
                notes.append(
                    {
                        "solver": self.name,
                        "code": "foot_planted",
                        "id": actor.id,
                        "from_y": round(float(actor.hull.transform.position[1]), 6),
                        "to_y": GROUND_Y,
                    }
                )
                actor.hull.transform.position = planted

        held = {
            it.prop_id
            for it in out.all_interactions()
            if it.kind in ("hold", "hand_off")
        }
        hulls = {h.id: h for h in out.all_hulls()}
        actor_ids = {a.id for a in out.actors}

        for it in out.all_interactions():
            if it.position is None or it.actor_id not in actor_ids:
                continue
            actor = out.actor(it.actor_id)
            base = actor.hull.transform.position
            height = actor.hull.bounds()[1][1] - actor.hull.bounds()[0][1]
            shoulder = (base[0], base[1] + SHOULDER_RATIO * height, base[2])
            reach = max_reach_for_height(height, self.reach_ratio)
            clamped, was = self.clamp_reach(shoulder, it.position, reach)
            if was:
                notes.append(
                    {
                        "solver": self.name,
                        "code": "reach_clamped",
                        "id": actor.id,
                        "prop_id": it.prop_id,
                        "max_reach_m": round(reach, 6),
                        "target": [round(c, 6) for c in clamped],
                    }
                )

        bodies = []
        for hid in sorted(hulls):
            h = hulls[hid]
            movable = hid in actor_ids or (not h.static and hid not in held)
            bodies.append(Body(hid, tuple(h.transform.position), _xz_radius(h), movable))
        separated, sep_notes = self.separate(bodies)
        notes.extend(sep_notes)
        for b in separated:
            hulls[b.id].transform.position = b.position
        return out, notes

"""Look-at gaze with yaw and pitch clamps."""

from __future__ import annotations

import math
from typing import Any

from scene2render.interfaces import SolverPlugin
from scene2render.ir.models import SceneIR, Vec3


def _norm(v: Vec3) -> Vec3:
    n = math.sqrt(sum(c * c for c in v))
    if n < 1e-12:
        return (0.0, 0.0, -1.0)
    return (v[0] / n, v[1] / n, v[2] / n)


class RigGazeSolver(SolverPlugin):
    name = "rig_gaze"

    def solve(self, scene: SceneIR) -> tuple[SceneIR, list[dict[str, Any]]]:
        notes: list[dict[str, Any]] = []
        for actor in scene.actors:
            if not actor.look_at:
                continue
            target = scene.actor(actor.look_at)
            if target is None:
                notes.append({"solver": self.name, "actor": actor.id, "code": "missing_target", "target": actor.look_at})
                continue
            eye = actor.eye()
            goal = target.eye()
            desired = _norm((goal[0] - eye[0], goal[1] - eye[1], goal[2] - eye[2]))
            facing = _norm((actor.facing[0], 0.0, actor.facing[2]))
            fx, fz = facing[0], facing[2]
            dx, dz = desired[0], desired[2]
            cross = fx * dz - fz * dx
            dot = fx * dx + fz * dz
            yaw = math.degrees(math.atan2(cross, dot))
            horiz = math.sqrt(dx * dx + dz * dz)
            pitch = math.degrees(math.atan2(desired[1], horiz if horiz > 1e-12 else 1e-12))
            yaw_c = max(-actor.gaze_yaw_limit_deg, min(actor.gaze_yaw_limit_deg, yaw))
            pitch_c = max(-actor.gaze_pitch_limit_deg, min(actor.gaze_pitch_limit_deg, pitch))
            clamped = abs(yaw_c - yaw) > 1e-6 or abs(pitch_c - pitch) > 1e-6
            if clamped:
                yr = math.radians(yaw_c)
                pr = math.radians(pitch_c)
                # Inverse of the yaw measure above.
                rx = fx * math.cos(yr) - fz * math.sin(yr)
                rz = fx * math.sin(yr) + fz * math.cos(yr)
                actor.gaze = _norm((rx * math.cos(pr), math.sin(pr), rz * math.cos(pr)))
                notes.append({
                    "solver": self.name,
                    "actor": actor.id,
                    "code": "gaze_clamped",
                    "yaw_deg": round(yaw, 4),
                    "pitch_deg": round(pitch, 4),
                    "yaw_clamped_deg": round(yaw_c, 4),
                    "pitch_clamped_deg": round(pitch_c, 4),
                })
            else:
                actor.gaze = desired
        return scene, notes

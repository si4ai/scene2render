"""180-degree line of action across consecutive shots."""

from __future__ import annotations

from scene2render.gates.engine import GateFinding
from scene2render.interfaces import ContinuityGate
from scene2render.ir.models import SceneIR, Vec3


def side_of_line(a: Vec3, b: Vec3, p: Vec3) -> float:
    """Signed side of point p relative to directed line a -> b on the ground plane (X, Z)."""
    return (b[0] - a[0]) * (p[2] - a[2]) - (b[2] - a[2]) * (p[0] - a[0])


class Axis180Gate(ContinuityGate):
    name = "axis_180"

    def check(self, scene: SceneIR) -> list[GateFinding]:
        findings: list[GateFinding] = []
        pair = scene.axis_subjects
        if pair is None:
            if len(scene.actors) >= 2:
                pair = (scene.actors[0].id, scene.actors[1].id)
            else:
                return findings
        left = scene.actor(pair[0])
        right = scene.actor(pair[1])
        if left is None or right is None:
            findings.append(GateFinding(self.name, "", "unknown_axis", "axis subjects are not in the scene"))
            return findings
        a = left.hull.transform.position
        b = right.hull.transform.position
        prev_side = 0
        prev_shot = ""
        for shot in scene.shots:
            s = side_of_line(a, b, shot.camera.position)
            side = 0 if abs(s) < 1e-6 else (1 if s > 0 else -1)
            if side == 0:
                findings.append(GateFinding(self.name, shot.id, "on_axis", "camera sits on the line of action", "warn"))
            if prev_side and side and side != prev_side:
                findings.append(
                    GateFinding(
                        self.name,
                        shot.id,
                        "axis_crossed",
                        f"camera crosses the 180-degree line between {prev_shot} and {shot.id}",
                    )
                )
            if side:
                prev_side = side
                prev_shot = shot.id
        return findings

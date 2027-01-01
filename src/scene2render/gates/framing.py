"""Frustum, visibility, and occlusion checks."""

from __future__ import annotations

from scene2render.gates.engine import GateFinding
from scene2render.interfaces import ContinuityGate
from scene2render.ir.models import SceneIR
from scene2render.ir.visibility import camera_basis, in_frustum, occluded_by, project


class FramingGate(ContinuityGate):
    name = "framing"

    def check(self, scene: SceneIR) -> list[GateFinding]:
        findings: list[GateFinding] = []
        hulls = scene.all_hulls()
        for shot in scene.shots:
            basis = camera_basis(shot.camera)
            subjects = shot.subjects or [a.id for a in scene.actors]
            for sid in subjects:
                actor = scene.actor(sid)
                hull = actor.hull if actor else next((h for h in scene.hulls if h.id == sid), None)
                if hull is None:
                    findings.append(GateFinding(self.name, shot.id, "unknown_subject", f"subject {sid} is not in the scene"))
                    continue
                center = actor.eye() if actor else hull.center()
                proj = project(basis, center)
                if proj is None:
                    findings.append(GateFinding(self.name, shot.id, "behind_camera", f"{sid} is behind the camera"))
                    continue
                if not in_frustum(basis, center):
                    findings.append(GateFinding(self.name, shot.id, "out_of_frame", f"{sid} is outside the frame"))
                    continue
                blocker = occluded_by(shot.camera, hull, hulls)
                if blocker:
                    findings.append(GateFinding(self.name, shot.id, "occluded", f"{sid} is occluded by {blocker}", "warn"))
        return findings

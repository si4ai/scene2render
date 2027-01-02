"""motion continuity: camera teleports and mid-shot 180-degree crossings."""

from __future__ import annotations

import math

from scene2render.gates.axis_180 import side_of_line
from scene2render.gates.engine import GateFinding
from scene2render.interfaces import ContinuityGate
from scene2render.ir.models import SceneIR, Vec3
from scene2render.solvers.motion import DeterministicMotionSolver, MotionSolver

# A single frame step longer than this multiple of the shot's median step,
# and longer than MIN_JUMP_M, is a teleport.
TELEPORT_RATIO = 4.0
MIN_JUMP_M = 0.5
# With fewer than three steps there is no median to compare against; a step
# longer than this fraction of the camera-to-look-at distance is a teleport.
SHORT_PATH_FRACTION = 0.5


def _dist(a: Vec3, b: Vec3) -> float:
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


class MotionContinuityGate(ContinuityGate):
    """checks moving shots (two or more keyframes). static shots are skipped."""

    name = "motion_continuity"

    def __init__(self, solver: MotionSolver | None = None) -> None:
        self.solver = solver or DeterministicMotionSolver()

    def check(self, scene: SceneIR) -> list[GateFinding]:
        findings: list[GateFinding] = []
        pair = scene.axis_subjects
        if pair is None and len(scene.actors) >= 2:
            pair = (scene.actors[0].id, scene.actors[1].id)
        axis = None
        if pair is not None:
            left, right = scene.actor(pair[0]), scene.actor(pair[1])
            if left is not None and right is not None:
                axis = (left.hull.transform.position, right.hull.transform.position)

        for shot in scene.shots:
            if not shot.has_motion:
                continue
            samples = self.solver.sample_shot_frames(scene, shot)
            steps = [_dist(samples[i].camera_pos, samples[i + 1].camera_pos) for i in range(len(samples) - 1)]
            if steps:
                if len(steps) >= 3:
                    med = _median(steps)
                    limit = max(MIN_JUMP_M, TELEPORT_RATIO * med)
                else:
                    ref = _dist(shot.camera.position, shot.camera.look_at)
                    limit = max(MIN_JUMP_M, SHORT_PATH_FRACTION * ref)
                for i, step in enumerate(steps):
                    if step > limit:
                        findings.append(
                            GateFinding(
                                self.name,
                                shot.id,
                                "camera_teleport",
                                f"camera jumps {step:.3f} m between frames {samples[i].frame} and "
                                f"{samples[i + 1].frame} (limit {limit:.3f} m)",
                            )
                        )
            if axis is not None:
                prev_side = 0
                prev_frame = samples[0].frame if samples else 0
                for s in samples:
                    v = side_of_line(axis[0], axis[1], s.camera_pos)
                    side = 0 if abs(v) < 1e-6 else (1 if v > 0 else -1)
                    if prev_side and side and side != prev_side:
                        findings.append(
                            GateFinding(
                                self.name,
                                shot.id,
                                "mid_shot_axis_crossed",
                                f"camera crosses the 180-degree line mid-shot between frames {prev_frame} and {s.frame}",
                            )
                        )
                    if side:
                        prev_side = side
                        prev_frame = s.frame
        return findings

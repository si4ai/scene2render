"""occlusion and disocclusion masks between consecutive frames of a moving shot."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from scene2render.ir.models import SceneIR, Shot
from scene2render.solvers.motion import DeterministicMotionSolver, MotionSolver, shot_at_sample


@dataclass(frozen=True)
class DisocclusionResult:
    """masks for one frame pair, plus coverage fractions of the frame."""

    disocclusion_mask: np.ndarray  # uint8, 255 where a subject pixel is newly revealed
    occlusion_mask: np.ndarray  # uint8, 255 where a subject pixel is newly hidden
    stats: dict[str, float]


class DisocclusionSolver(ABC):
    """compares consecutive rendered frames of a moving shot."""

    name: str = "disocclusion"

    @abstractmethod
    def compare(
        self,
        prev_id: np.ndarray,
        prev_depth: np.ndarray,
        curr_id: np.ndarray,
        curr_depth: np.ndarray,
    ) -> DisocclusionResult:
        """return disocclusion and occlusion masks for the pair."""

    @abstractmethod
    def solve_shot(self, scene: SceneIR, shot: Shot, width: int, height: int) -> dict:
        """render the shot's sampled frames and accumulate masks over the shot."""


class DepthIdDisocclusionSolver(DisocclusionSolver):
    """screen-space comparison of instance ID between consecutive frames, with
    depth confirming that a changed pixel is a surface rather than empty.

    A pixel is disoccluded when the current frame shows a subject there and
    the previous frame showed background or a different instance. a pixel is
    occluded when the previous frame showed a subject there and the current
    frame shows background or a different instance. normalized depth is
    scaled per frame, so it is not compared across frames; a foreground ID
    with zero depth is treated as background.
    """

    name = "depth_id_disocclusion"

    def __init__(self, motion: MotionSolver | None = None, depth_epsilon: float = 0.05) -> None:
        self.motion = motion or DeterministicMotionSolver()
        self.depth_epsilon = float(depth_epsilon)

    def compare(self, prev_id, prev_depth, curr_id, curr_depth) -> DisocclusionResult:
        prev_id = np.asarray(prev_id)
        curr_id = np.asarray(curr_id)
        prev_depth = np.asarray(prev_depth, dtype=np.float32)
        curr_depth = np.asarray(curr_depth, dtype=np.float32)
        curr_fg = (curr_id > 0) & (curr_depth > 0)
        prev_fg = (prev_id > 0) & (prev_depth > 0)
        revealed = curr_fg & (~prev_fg | (prev_id != curr_id))
        hidden = prev_fg & (~curr_fg | (prev_id != curr_id))
        dis = np.where(revealed, 255, 0).astype(np.uint8)
        occ = np.where(hidden, 255, 0).astype(np.uint8)
        total = float(dis.size) or 1.0
        stats = {
            "disoccluded_pixels": int(revealed.sum()),
            "occluded_pixels": int(hidden.sum()),
            "disoccluded_fraction": round(float(revealed.sum()) / total, 6),
            "occluded_fraction": round(float(hidden.sum()) / total, 6),
        }
        return DisocclusionResult(dis, occ, stats)

    def solve_shot(self, scene: SceneIR, shot: Shot, width: int = 320, height: int = 180) -> dict:
        samples = self.motion.sample_shot_frames(scene, shot)
        dis_union = np.zeros((height, width), dtype=np.uint8)
        occ_union = np.zeros((height, width), dtype=np.uint8)
        pairs = []
        prev = None
        last = None
        for sample in samples:
            posed_scene, posed_shot = shot_at_sample(scene, shot, sample)
            from scene2render.exporters.video_tensors import render_controls

            controls = render_controls(posed_scene, posed_shot, width, height)
            last = (sample, controls)
            if prev is not None:
                res = self.compare(prev[1]["id_mask"], prev[1]["depth"], controls["id_mask"], controls["depth"])
                dis_union = np.maximum(dis_union, res.disocclusion_mask)
                occ_union = np.maximum(occ_union, res.occlusion_mask)
                pairs.append({"from_frame": prev[0].frame, "to_frame": sample.frame, **res.stats})
            prev = (sample, controls)
        total = float(dis_union.size) or 1.0
        return {
            "disocclusion_mask": dis_union,
            "occlusion_mask": occ_union,
            "frames": [s.to_dict() for s in samples],
            "last_sample": last[0] if last else None,
            "last_controls": last[1] if last else None,
            "pairs": pairs,
            "stats": {
                "frame_count": len(samples),
                "pair_count": len(pairs),
                "disoccluded_pixels": int((dis_union > 0).sum()),
                "occluded_pixels": int((occ_union > 0).sum()),
                "disoccluded_fraction": round(float((dis_union > 0).sum()) / total, 6),
                "occluded_fraction": round(float((occ_union > 0).sum()) / total, 6),
            },
        }

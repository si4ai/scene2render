"""post-render audit: compare rendered or generated frames against the intended scene."""

from __future__ import annotations

import json
from abc import abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from scene2render.emitters.default_pass import BG, instance_color
from scene2render.errors import Scene2RenderError
from scene2render.interfaces import PostAuditor

IOU_MIN = 0.6
DRIFT_MAX = 0.08
POLARITY_MARGIN = 0.15
COLOR_TOLERANCE = 24.0
SIDE_DEADBAND = 0.04


@dataclass(frozen=True)
class AuditFinding:
    code: str
    severity: str
    shot_id: str
    metric: float
    threshold: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "shot_id": self.shot_id,
            "metric": round(float(self.metric), 6),
            "threshold": float(self.threshold),
            "detail": self.detail,
        }


@dataclass
class AuditReport:
    passed: bool
    findings: list[AuditFinding] = field(default_factory=list)
    shots: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "shots": list(self.shots),
            "findings": [f.to_dict() for f in self.findings],
            "summary": dict(self.summary),
        }


class FrameAuditor(PostAuditor):
    """PostAuditor that returns a typed AuditReport."""

    @abstractmethod
    def audit_frames(self, bundle: Path, frames: Path) -> AuditReport:
        """compare frames against the bundle and return the report."""

    def audit(self, bundle: Path, frames: Path) -> dict[str, Any]:
        return self.audit_frames(bundle, frames).to_dict()


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _resize_like(img: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if img.shape[:2] == shape:
        return img
    h, w = shape
    return np.asarray(Image.fromarray(img, "RGB").resize((w, h), Image.NEAREST), dtype=np.uint8)


def _reference_id(bundle: Path, shot: str) -> Path | None:
    for rel in (f"renders/{shot}_id.png", f"payload/{shot}.id.png"):
        p = bundle / rel
        if p.is_file():
            return p
    return None


def _candidate(frames: Path, shot: str) -> Path | None:
    for name in (f"{shot}_id.png", f"{shot}.id.png", f"{shot}.png", f"{shot}_depth.png", f"{shot}.depth.png"):
        p = frames / name
        if p.is_file():
            return p
    return None


def _palette_mask(img: np.ndarray, colors: list[tuple[int, int, int]]) -> tuple[np.ndarray, np.ndarray] | None:
    """foreground mask and per-pixel instance label when the image uses the ID palette."""
    px = img.astype(np.float32)
    bg = np.array(BG, dtype=np.float32)
    labels = np.zeros(img.shape[:2], dtype=np.int32)
    known = np.linalg.norm(px - bg, axis=-1) <= COLOR_TOLERANCE
    for i, c in enumerate(colors, start=1):
        m = np.linalg.norm(px - np.array(c, dtype=np.float32), axis=-1) <= COLOR_TOLERANCE
        labels[m] = i
        known |= m
    if known.mean() < 0.98:
        return None
    return labels > 0, labels


def _generic_mask(img: np.ndarray) -> np.ndarray:
    """foreground for an arbitrary frame: pixels unlike the border color, or bright in grayscale."""
    px = img.astype(np.float32)
    border = np.concatenate([px[0], px[-1], px[:, 0], px[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    return np.linalg.norm(px - bg, axis=-1) > 40.0


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


def _centroid(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    h, w = mask.shape
    return (float(xs.mean() + 0.5) / w, float(ys.mean() + 0.5) / h)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _color_order(labels: np.ndarray) -> list[int]:
    cents = []
    for i in np.unique(labels):
        if i == 0:
            continue
        xs = np.nonzero(labels == i)[1]
        cents.append((float(xs.mean()), int(i)))
    return [i for _, i in sorted(cents)]


class DeterministicFrameAuditor(FrameAuditor):
    """pure numpy/Pillow checks: silhouette IoU, polarity, framing drift, cut seams."""

    name = "deterministic"

    def __init__(self, iou_min: float = IOU_MIN, drift_max: float = DRIFT_MAX) -> None:
        self.iou_min = iou_min
        self.drift_max = drift_max

    def audit_frames(self, bundle: Path, frames: Path) -> AuditReport:
        bundle = Path(bundle)
        frames = Path(frames)
        ir_path = bundle / "ir.scene.json"
        if not ir_path.is_file():
            raise Scene2RenderError("bundle has no ir.scene.json")
        if not frames.is_dir():
            raise Scene2RenderError("frames directory not found")
        ir = json.loads(ir_path.read_text(encoding="utf-8"))
        shot_ids = [s["id"] for s in ir.get("shots", [])]
        hull_ids = [a["hull"]["id"] for a in ir.get("actors", [])] + [h["id"] for h in ir.get("hulls", [])]
        colors = [instance_color(h) for h in hull_ids]

        findings: list[AuditFinding] = []
        # per shot: candidate left-to-right instance order and reference order, plus polarity verdict.
        seq: list[dict[str, Any]] = []
        for shot in shot_ids:
            ref_path = _reference_id(bundle, shot)
            if ref_path is None:
                raise Scene2RenderError(f"bundle has no reference ID pass for shot {shot}")
            ref = _load_rgb(ref_path)
            ref_pal = _palette_mask(ref, colors)
            ref_mask = ref_pal[0] if ref_pal else _generic_mask(ref)
            ref_labels = ref_pal[1] if ref_pal else ref_mask.astype(np.int32)

            cand_path = _candidate(frames, shot)
            if cand_path is None:
                findings.append(AuditFinding("frame_missing", "error", shot, 0.0, 1.0, "no rendered frame for this shot"))
                seq.append({"shot": shot, "ref_order": _color_order(ref_labels), "cand_order": None, "flipped": None})
                continue
            cand_raw = _load_rgb(cand_path)
            ref_h, ref_w = ref.shape[:2]
            cand_h, cand_w = cand_raw.shape[:2]
            if cand_h > 0 and ref_h > 0:
                ref_aspect = ref_w / ref_h
                cand_aspect = cand_w / cand_h
                if abs(ref_aspect - cand_aspect) / ref_aspect > 0.02:
                    findings.append(AuditFinding(
                        "aspect_mismatch", "error", shot, cand_aspect, ref_aspect,
                        "rendered frame aspect ratio does not match the reference pass",
                    ))
            cand = _resize_like(cand_raw, ref.shape[:2])
            cand_pal = _palette_mask(cand, colors)
            if cand_pal is not None:
                cand_mask, cand_labels = cand_pal
            else:
                cand_mask = _generic_mask(cand)
                cand_labels = None

            iou = _iou(ref_mask, cand_mask)
            if iou < self.iou_min:
                findings.append(AuditFinding(
                    "silhouette_iou", "error", shot, iou, self.iou_min,
                    "rendered silhouette does not match the intended ID mask",
                ))

            flipped = False
            ref_prof = ref_mask.sum(axis=0).astype(np.float64)
            cand_prof = cand_mask.sum(axis=0).astype(np.float64)
            same = _corr(ref_prof, cand_prof)
            mirror = _corr(ref_prof[::-1], cand_prof)
            if mirror > same + POLARITY_MARGIN:
                flipped = True
            ref_order = _color_order(ref_labels)
            cand_order = _color_order(cand_labels) if cand_labels is not None else None
            if cand_order is not None and len(ref_order) >= 2 and cand_order == list(reversed(ref_order)) and cand_order != ref_order:
                flipped = True
            if flipped:
                findings.append(AuditFinding(
                    "polarity_flip", "error", shot, mirror - same, POLARITY_MARGIN,
                    "frame is mirrored: left-right polarity or visible face side does not match the intended staging",
                ))

            rc = _centroid(ref_mask)
            cc = _centroid(cand_mask)
            if rc is not None and cc is not None and not flipped:
                drift = float(np.hypot(cc[0] - rc[0], cc[1] - rc[1]))
                if drift > self.drift_max:
                    findings.append(AuditFinding(
                        "framing_drift", "error", shot, drift, self.drift_max,
                        "subject centroid drifted from the intended camera projection",
                    ))
            if cc is not None and not (0.0 <= cc[0] <= 1.0 and 0.0 <= cc[1] <= 1.0):
                findings.append(AuditFinding("framing_bounds", "error", shot, 1.0, 0.0, "subject centroid is outside the frame"))
            seq.append({"shot": shot, "ref_order": ref_order, "cand_order": cand_order, "flipped": flipped, "ref_c": rc, "cand_c": cc})

        for a, b in zip(seq, seq[1:]):
            if a["flipped"] is None or b["flipped"] is None:
                continue
            jump = False
            detail = ""
            if a["cand_order"] is not None and b["cand_order"] is not None and len(a["ref_order"]) >= 2 and len(b["ref_order"]) >= 2:
                ref_same = a["ref_order"] == b["ref_order"]
                cand_rev = a["cand_order"] == list(reversed(b["cand_order"])) and a["cand_order"] != b["cand_order"]
                ref_rev = a["ref_order"] == list(reversed(b["ref_order"])) and a["ref_order"] != b["ref_order"]
                cand_same = a["cand_order"] == b["cand_order"]
                if (ref_same and cand_rev) or (ref_rev and cand_same):
                    jump = True
                    detail = "left-right order of instances changes across the cut differently than intended"
            if not jump and a["flipped"] != b["flipped"]:
                jump = True
                detail = "one side of the cut is mirrored relative to its intended staging"
            if jump:
                findings.append(AuditFinding(
                    "cut_seam_flip", "error", f"{a['shot']}->{b['shot']}", 1.0, 0.0, detail,
                ))

        errors = [f for f in findings if f.severity == "error"]
        summary = {
            "shots": len(shot_ids),
            "errors": len(errors),
            "warnings": len(findings) - len(errors),
            "codes": sorted({f.code for f in findings}),
            "thresholds": {"silhouette_iou_min": self.iou_min, "framing_drift_max": self.drift_max},
        }
        return AuditReport(passed=not errors, findings=findings, shots=shot_ids, summary=summary)

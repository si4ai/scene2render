"""Optional ONNX Runtime photoreal frame auditor with deterministic fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np

from scene2render.errors import Scene2RenderError
from scene2render.runtime.post_audit import (
    DRIFT_MAX,
    IOU_MIN,
    AuditFinding,
    AuditReport,
    DeterministicFrameAuditor,
    FrameAuditor,
    _candidate,
    _load_rgb,
    _reference_id,
)

PREFERRED_PROVIDERS = (
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "CPUExecutionProvider",
)
POSE_DRIFT_MAX = 0.15
DEPTH_DRIFT_MAX = 0.15


def select_execution_providers(available: list[str]) -> list[str]:
    """Order ONNX Runtime execution providers: CUDA -> DirectML -> CPU."""
    avail = list(available)
    ordered = [p for p in PREFERRED_PROVIDERS if p in avail]
    if ordered:
        return ordered
    return avail or ["CPUExecutionProvider"]


class OnnxBackend(Protocol):
    """Pluggable ONNX Runtime backend protocol so tests can inject mocks without binaries."""

    def available_providers(self) -> list[str]:
        ...

    def create_session(self, model_path: str | Path, providers: list[str]) -> Any:
        ...


class OnnxRuntimeBackend:
    """Live onnxruntime adapter (requires optional extra scene2render[audit-gpu])."""

    def _import_ort(self) -> Any:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise Scene2RenderError(
                "NeuralFrameAuditor requires the optional audit-gpu extra: pip install 'scene2render[audit-gpu]'"
            ) from exc
        return ort

    def available_providers(self) -> list[str]:
        ort = self._import_ort()
        return list(ort.get_available_providers())

    def create_session(self, model_path: str | Path, providers: list[str]) -> Any:
        ort = self._import_ort()
        return ort.InferenceSession(str(model_path), providers=providers)


def _extract_scores(outputs: Any) -> tuple[float, float]:
    """Extract (pose_drift, depth_drift) floats from a session.run() result."""
    if isinstance(outputs, dict):
        pose = float(np.asarray(outputs.get("pose_drift", 0.0), dtype=np.float32).mean())
        depth = float(np.asarray(outputs.get("depth_drift", 0.0), dtype=np.float32).mean())
        return pose, depth
    if isinstance(outputs, (list, tuple)):
        pose = float(np.asarray(outputs[0], dtype=np.float32).mean()) if len(outputs) >= 1 else 0.0
        depth = float(np.asarray(outputs[1], dtype=np.float32).mean()) if len(outputs) >= 2 else 0.0
        return pose, depth
    raise Scene2RenderError("unexpected ONNX session output format")


def _session_input_name(session: Any) -> str:
    if hasattr(session, "get_inputs"):
        inputs = session.get_inputs()
        if inputs:
            first = inputs[0]
            return str(getattr(first, "name", first))
    return "image"


def _session_providers(session: Any, fallback: list[str]) -> list[str]:
    if hasattr(session, "get_providers"):
        return list(session.get_providers())
    return list(fallback)


class NeuralFrameAuditor(FrameAuditor):
    """Runs DeterministicFrameAuditor first, then optional ONNX photoreal pose/depth checks."""

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        session: Any = None,
        backend: OnnxBackend | None = None,
        iou_min: float = IOU_MIN,
        drift_max: float = DRIFT_MAX,
        pose_drift_max: float = POSE_DRIFT_MAX,
        depth_drift_max: float = DEPTH_DRIFT_MAX,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self._session = session
        self.backend: OnnxBackend = backend or OnnxRuntimeBackend()
        self.iou_min = float(iou_min)
        self.drift_max = float(drift_max)
        self.pose_drift_max = float(pose_drift_max)
        self.depth_drift_max = float(depth_drift_max)

    def _resolve_session(self) -> tuple[Any | None, list[str]]:
        if self._session is not None:
            providers = _session_providers(self._session, ["CPUExecutionProvider"])
            return self._session, providers
        if self.model_path is None:
            return None, []
        providers = select_execution_providers(self.backend.available_providers())
        session = self.backend.create_session(self.model_path, providers)
        return session, _session_providers(session, providers)

    def audit_frames(self, bundle: Path, frames: Path) -> AuditReport:
        bundle = Path(bundle)
        frames = Path(frames)
        base = DeterministicFrameAuditor(iou_min=self.iou_min, drift_max=self.drift_max).audit_frames(bundle, frames)
        session, providers = self._resolve_session()
        if session is None:
            summary = dict(base.summary)
            summary["neural"] = {"enabled": False, "providers": [], "shots_checked": 0}
            return AuditReport(passed=base.passed, findings=list(base.findings), shots=list(base.shots), summary=summary)

        findings = list(base.findings)
        input_name = _session_input_name(session)
        checked = 0
        for shot in base.shots:
            ref_path = _reference_id(bundle, shot)
            cand_path = _candidate(frames, shot)
            if ref_path is None or cand_path is None:
                continue
            cand_rgb = _load_rgb(cand_path)
            tensor = np.transpose(cand_rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
            outputs = session.run(None, {input_name: tensor})
            pose_drift, depth_drift = _extract_scores(outputs)
            checked += 1
            if pose_drift > self.pose_drift_max:
                findings.append(
                    AuditFinding(
                        "neural_pose_mismatch",
                        "error",
                        shot,
                        pose_drift,
                        self.pose_drift_max,
                        f"neural pose drift {pose_drift:.3f} exceeds threshold {self.pose_drift_max:.3f}",
                    )
                )
            if depth_drift > self.depth_drift_max:
                findings.append(
                    AuditFinding(
                        "neural_depth_drift",
                        "error",
                        shot,
                        depth_drift,
                        self.depth_drift_max,
                        f"neural depth drift {depth_drift:.3f} exceeds threshold {self.depth_drift_max:.3f}",
                    )
                )

        errors = [f for f in findings if f.severity == "error"]
        summary = dict(base.summary)
        summary["errors"] = len(errors)
        summary["warnings"] = len(findings) - len(errors)
        summary["codes"] = sorted({f.code for f in findings})
        summary["neural"] = {
            "enabled": True,
            "providers": providers,
            "shots_checked": checked,
            "thresholds": {
                "pose_drift_max": self.pose_drift_max,
                "depth_drift_max": self.depth_drift_max,
            },
        }
        return AuditReport(passed=not errors, findings=findings, shots=list(base.shots), summary=summary)

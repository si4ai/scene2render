"""Factory: builds the concrete Pipeline from the abstract contracts."""

from __future__ import annotations

from scene2render.compute import select_backend
from scene2render.emitters.default_pass import DefaultPassEmitter
from scene2render.errors import Scene2RenderError
from scene2render.exporters.adobe_slots import AdobeSlotsExporter
from scene2render.exporters.blender_bpy import DEVICES as BLENDER_DEVICES
from scene2render.exporters.blender_bpy import BlenderBpyExporter
from scene2render.exporters.bundle import DefaultAnimatronicExporter
from scene2render.exporters.resolve_fusion import ResolveFusionExporter
from scene2render.exporters.video_tensors import VideoTensorsExporter
from scene2render.gates.axis_180 import Axis180Gate
from scene2render.gates.contacts import ContactsGate
from scene2render.gates.engine import GateEngine
from scene2render.gates.framing import FramingGate
from scene2render.gates.motion import MotionContinuityGate
from scene2render.ingestors.yaml_blocking import YamlBlockingIngestor
from scene2render.ir.normalizer import DefaultFrameNormalizer
from scene2render.pipeline import Pipeline
from scene2render.runtime.post_audit import DeterministicFrameAuditor, FrameAuditor
from scene2render.solvers.rig_gaze import RigGazeSolver


TARGETS = ("animatronic", "default_pass", "video_tensors", "blender_bpy", "resolve_fusion", "adobe_slots")


def build_pipeline(
    device: str | None = None, quarantine_dropped: int | None = None, target: str = "animatronic"
) -> Pipeline:
    backend, fallback = select_backend(device)
    engine = GateEngine([FramingGate(), Axis180Gate(), MotionContinuityGate(), ContactsGate()])
    if quarantine_dropped is not None:
        engine.quarantine_dropped = quarantine_dropped
    if target in ("animatronic", "default_pass"):
        exporter = DefaultAnimatronicExporter(DefaultPassEmitter(backend))
    elif target == "video_tensors":
        exporter = VideoTensorsExporter()
    elif target == "blender_bpy":
        requested = device or "auto"
        if requested not in BLENDER_DEVICES:
            raise Scene2RenderError(f"unknown blender_bpy device: {requested} (choose auto, cpu, cuda, optix)")
        exporter = BlenderBpyExporter(device=requested)
    elif target == "resolve_fusion":
        exporter = ResolveFusionExporter()
    elif target == "adobe_slots":
        exporter = AdobeSlotsExporter(DefaultPassEmitter(backend))
    else:
        raise Scene2RenderError(f"unknown target: {target}")
    exporter.compute_fallback = fallback
    return Pipeline(
        ingestor=YamlBlockingIngestor(),
        normalizer=DefaultFrameNormalizer(),
        solvers=[RigGazeSolver()],
        gates=engine,
        exporter=exporter,
        backend=backend,
    )


def build_auditor() -> FrameAuditor:
    return DeterministicFrameAuditor()

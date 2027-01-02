"""Factory: the only place that names concrete implementations."""

from __future__ import annotations

from scene2render.compute import select_backend
from scene2render.emitters.default_pass import DefaultPassEmitter
from scene2render.exporters.bundle import DefaultAnimatronicExporter
from scene2render.gates.axis_180 import Axis180Gate
from scene2render.gates.engine import GateEngine
from scene2render.gates.framing import FramingGate
from scene2render.ingestors.yaml_blocking import YamlBlockingIngestor
from scene2render.ir.normalizer import DefaultFrameNormalizer
from scene2render.pipeline import Pipeline
from scene2render.solvers.rig_gaze import RigGazeSolver


def build_pipeline(device: str | None = None, quarantine_dropped: int | None = None) -> Pipeline:
    backend, fallback = select_backend(device)
    engine = GateEngine([FramingGate(), Axis180Gate()])
    if quarantine_dropped is not None:
        engine.quarantine_dropped = quarantine_dropped
    exporter = DefaultAnimatronicExporter(DefaultPassEmitter(backend))
    exporter.compute_fallback = fallback
    return Pipeline(
        ingestor=YamlBlockingIngestor(),
        normalizer=DefaultFrameNormalizer(),
        solvers=[RigGazeSolver()],
        gates=engine,
        exporter=exporter,
        backend=backend,
    )

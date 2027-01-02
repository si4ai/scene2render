"""Pipeline: wires stages through the abstract contracts only."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scene2render.interfaces import (
    ComputeBackend,
    FrameNormalizer,
    Ingestor,
    SolverPlugin,
    TargetExporter,
)
from scene2render.gates.engine import GateEngine, GateReport
from scene2render.ir.identifiers import validate_scene_identifiers
from scene2render.ir.models import SceneIR


@dataclass
class Pipeline:
    ingestor: Ingestor
    normalizer: FrameNormalizer
    solvers: list[SolverPlugin] = field(default_factory=list)
    gates: GateEngine | None = None
    exporter: TargetExporter | None = None
    backend: ComputeBackend | None = None

    def ingest(self, path: Path) -> SceneIR:
        raw = self.ingestor.ingest(Path(path))
        scene = self.normalizer.normalize(raw)
        for solver in self.solvers:
            scene, notes = solver.solve(scene)
            scene.diagnostics.extend(notes)
        return scene

    def gate(self, scene: SceneIR) -> GateReport:
        if self.gates is None:
            raise RuntimeError("pipeline has no gate engine")
        return self.gates.run(scene)

    def export(self, scene: SceneIR, report: GateReport, out_dir: Path, **options: Any) -> Path:
        if self.exporter is None:
            raise RuntimeError("pipeline has no exporter")
        validate_scene_identifiers(scene)
        return self.exporter.export(scene, report, Path(out_dir), backend=self.backend, **options)

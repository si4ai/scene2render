"""Every abstract contract cannot be instantiated, and concrete subclasses satisfy it."""

from __future__ import annotations

import inspect

import pytest

from scene2render import interfaces
from scene2render.compute import CpuBackend, select_backend
from scene2render.emitters.default_pass import DefaultPassEmitter
from scene2render.exporters.bundle import DefaultAnimatronicExporter
from scene2render.gates.axis_180 import Axis180Gate
from scene2render.gates.framing import FramingGate
from scene2render.ingestors.yaml_blocking import YamlBlockingIngestor
from scene2render.ir.normalizer import DefaultFrameNormalizer
from scene2render.solvers.rig_gaze import RigGazeSolver

BASES = [
    interfaces.Ingestor,
    interfaces.FrameNormalizer,
    interfaces.SolverPlugin,
    interfaces.ContinuityGate,
    interfaces.ComputeBackend,
    interfaces.SpatialEmitter,
    interfaces.TargetExporter,
    interfaces.PostAuditor,
]


@pytest.mark.parametrize("base", BASES, ids=lambda b: b.__name__)
def test_base_is_abstract(base):
    assert inspect.isabstract(base)
    with pytest.raises(TypeError):
        base()


@pytest.mark.parametrize(
    "impl, base",
    [
        (YamlBlockingIngestor, interfaces.Ingestor),
        (DefaultFrameNormalizer, interfaces.FrameNormalizer),
        (RigGazeSolver, interfaces.SolverPlugin),
        (FramingGate, interfaces.ContinuityGate),
        (Axis180Gate, interfaces.ContinuityGate),
        (CpuBackend, interfaces.ComputeBackend),
        (DefaultPassEmitter, interfaces.SpatialEmitter),
        (DefaultAnimatronicExporter, interfaces.TargetExporter),
    ],
    ids=lambda x: x.__name__,
)
def test_implementation_is_concrete_subclass(impl, base):
    assert issubclass(impl, base)
    assert not inspect.isabstract(impl)
    impl()


def test_cpu_backend_contract():
    backend = CpuBackend()
    assert isinstance(backend, interfaces.ComputeBackend)
    assert backend.available()
    assert backend.device() == "cpu"


def test_gpu_request_falls_back_to_cpu():
    backend, note = select_backend("cuda")
    assert backend.device() == "cpu"
    assert note and "cuda" in note


def test_schemas_are_json():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "schemas"
    for name in ("scene_ir.v0.1.schema.json", "bundle_manifest.v0.1.schema.json", "parity_report.v0.1.schema.json"):
        doc = json.loads((root / name).read_text(encoding="utf-8"))
        assert doc["type"] == "object"


def test_upcast_draft_to_v01():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "schemas" / "migrations" / "upcast_ir.py"
    spec = importlib.util.spec_from_file_location("upcast_ir", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.upcast({"id": "demo", "actors": [], "shots": []})
    assert out["schema_version"] == "0.1"
    assert out["scene_id"] == "demo"
    assert out["frame"]["up"] == "y_up"
    with pytest.raises(mod.UpcastError):
        mod.upcast({"schema_version": "9.9"})

"""Abstract contracts. The pipeline depends only on these bases."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from scene2render.gates.engine import GateFinding, GateReport
    from scene2render.ir.models import SceneIR


class Ingestor(ABC):
    """Reads one upstream source format into a raw scene dict."""

    name: str = "ingestor"

    @abstractmethod
    def ingest(self, path: Path) -> dict[str, Any]:
        """Return the raw scene mapping, before frame normalization."""

    @abstractmethod
    def accepts(self, path: Path) -> bool:
        """True when this ingestor handles the file."""


class FrameNormalizer(ABC):
    """Anti-corruption layer: arbitrary upstream frames to canonical IR."""

    @abstractmethod
    def normalize(self, raw: dict[str, Any]) -> "SceneIR":
        """Return a canonical right-handed, Y-up, meters, seconds scene."""


class SolverPlugin(ABC):
    """Optional domain solver that decorates a normalized scene."""

    name: str = "solver"

    @abstractmethod
    def solve(self, scene: "SceneIR") -> tuple["SceneIR", list[dict[str, Any]]]:
        """Return the solved scene and a list of diagnostic records."""


class ContinuityGate(ABC):
    """One cinematography or continuity rule."""

    name: str = "gate"

    @abstractmethod
    def check(self, scene: "SceneIR") -> list["GateFinding"]:
        """Return findings; an empty list means the rule holds."""


class ComputeBackend(ABC):
    """Array compute device. CPU is the deterministic default."""

    name: str = "compute"

    @abstractmethod
    def device(self) -> str:
        """Device label recorded in the bundle stat_block."""

    @abstractmethod
    def available(self) -> bool:
        """True when this backend can run on this machine."""


class SpatialEmitter(ABC):
    """Renders spatial proxy passes for a scene."""

    name: str = "emitter"

    @abstractmethod
    def emit(self, scene: "SceneIR", out_dir: Path) -> list[Path]:
        """Write pass images under out_dir and return the written paths."""


class TargetExporter(ABC):
    """Writes a target bundle and its parity receipts."""

    target: str = "target"

    @abstractmethod
    def capabilities(self) -> dict[str, str]:
        """Map each capability to the best status this target can honor."""

    @abstractmethod
    def export(self, scene: "SceneIR", report: "GateReport", out_dir: Path, **options: Any) -> Path:
        """Write the bundle directory and return its path."""


class PostAuditor(ABC):
    """Compares rendered or generated frames back against the intended scene."""

    @abstractmethod
    def audit(self, bundle: Path, frames: Path) -> dict[str, Any]:
        """Return an audit record."""

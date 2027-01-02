"""Gate runner, severity policy, and quarantine threshold."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from scene2render.interfaces import ContinuityGate

if TYPE_CHECKING:
    from scene2render.ir.models import SceneIR

SEVERITIES = ("error", "warn", "allow_override")

# The default pass drops two capabilities by design (world cache, disocclusion).
# More dropped entries than this quarantines the bundle.
DEFAULT_QUARANTINE_DROPPED = 2


@dataclass(frozen=True)
class GateFinding:
    gate: str
    shot: str
    code: str
    message: str
    severity: str = "error"

    def to_dict(self) -> dict:
        return {
            "gate": self.gate,
            "shot": self.shot,
            "code": self.code,
            "message": self.message,
            "severity": self.severity,
        }


@dataclass
class GateReport:
    findings: list[GateFinding] = field(default_factory=list)
    parity_dropped: int = 0
    quarantine_dropped: int = 0

    @property
    def errors(self) -> list[GateFinding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[GateFinding]:
        return [f for f in self.findings if f.severity == "warn"]

    @property
    def passed(self) -> bool:
        return not self.errors

    @property
    def quarantined(self) -> bool:
        return bool(self.errors) or self.parity_dropped > self.quarantine_dropped

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "quarantined": self.quarantined,
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "findings": [f.to_dict() for f in self.findings],
        }


class GateEngine:
    def __init__(self, gates: list[ContinuityGate], quarantine_dropped: int = DEFAULT_QUARANTINE_DROPPED) -> None:
        self.gates = list(gates)
        self.quarantine_dropped = quarantine_dropped

    def run(self, scene: "SceneIR", parity_dropped: int = 0) -> GateReport:
        findings: list[GateFinding] = []
        for gate in self.gates:
            for finding in gate.check(scene):
                override = scene.severity_overrides.get(gate.name)
                if override in SEVERITIES and finding.severity == "error":
                    finding = GateFinding(finding.gate, finding.shot, finding.code, finding.message, override)
                findings.append(finding)
        return GateReport(findings, parity_dropped, self.quarantine_dropped)

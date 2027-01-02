"""Compute backends. CPU is the default; optional GPU backends plug in here."""

from __future__ import annotations

from scene2render.interfaces import ComputeBackend


class CpuBackend(ComputeBackend):
    name = "cpu"

    def device(self) -> str:
        return "cpu"

    def available(self) -> bool:
        return True


class UnavailableGpuBackend(ComputeBackend):
    """Placeholder for a requested GPU backend that is not installed.

    Optional GPU backends (cuda, mps, rocm) arrive with the gpu extra. Until
    then a GPU request falls back to CPU and records the fallback.
    """

    def __init__(self, requested: str) -> None:
        self.requested = requested
        self.name = requested

    def device(self) -> str:
        return self.requested

    def available(self) -> bool:
        return False


def select_backend(requested: str | None = None) -> tuple[ComputeBackend, str | None]:
    """Pick a backend. Returns (backend, fallback_note).

    A missing or unavailable GPU backend falls back to CPU; the note says why.
    """
    if requested in (None, "", "cpu", "auto"):
        return CpuBackend(), None
    gpu = UnavailableGpuBackend(requested)
    if gpu.available():
        return gpu, None
    return CpuBackend(), f"requested {requested} is unavailable; fell back to cpu"

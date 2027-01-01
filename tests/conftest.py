from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(autouse=True)
def _telemetry_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """keep the suite from writing the default telemetry file."""
    monkeypatch.setenv("AED_TELEMETRY_PATH", "off")

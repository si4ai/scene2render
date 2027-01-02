from __future__ import annotations

from pathlib import Path

from scene2render.factory import build_pipeline

FIX = Path(__file__).resolve().parent / "fixtures"


def run(name: str):
    pipe = build_pipeline()
    scene = pipe.ingest(FIX / name)
    return scene, pipe.gate(scene)


def test_two_shot_passes():
    scene, report = run("two_shot_dialogue.yaml")
    assert report.passed, report.to_dict()
    assert not report.quarantined
    assert all(a.gaze is not None for a in scene.actors)


def test_ots_cut_crosses_axis():
    _, report = run("ots_cut_180_violation.yaml")
    assert not report.passed
    codes = {(f.gate, f.code) for f in report.findings}
    assert ("axis_180", "axis_crossed") in codes
    assert report.quarantined

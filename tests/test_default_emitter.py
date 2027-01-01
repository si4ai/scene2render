from __future__ import annotations

from pathlib import Path

from PIL import Image

from scene2render.factory import build_pipeline

FIX = Path(__file__).resolve().parent / "fixtures"


def test_default_pass_writes_deterministic_pngs(tmp_path):
    pipe = build_pipeline()
    scene = pipe.ingest(FIX / "two_shot_dialogue.yaml")
    emitter = pipe.exporter.emitter
    a = emitter.emit(scene, tmp_path / "a")
    b = emitter.emit(scene, tmp_path / "b")
    names = sorted(p.name for p in a)
    assert "contact_sheet.png" in names
    assert "two_shot.id.png" in names
    assert "two_shot.depth.png" in names
    assert "two_shot.normal.png" in names
    assert "two_shot.overlay.png" in names
    for left, right in zip(sorted(a), sorted(b)):
        assert left.read_bytes() == right.read_bytes()
    img = Image.open(tmp_path / "a" / "two_shot.id.png")
    assert img.size == (320, 180)
    raw = img.convert('RGB').tobytes()
    colors = {raw[i:i + 3] for i in range(0, len(raw), 3)}
    assert len(colors) > 1

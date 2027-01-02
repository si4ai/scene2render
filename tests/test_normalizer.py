from __future__ import annotations

from pathlib import Path

from scene2render.ingestors.yaml_blocking import YamlBlockingIngestor
from scene2render.ir.normalizer import DefaultFrameNormalizer

FIX = Path(__file__).resolve().parent / "fixtures"


def load(name: str):
    raw = YamlBlockingIngestor().ingest(FIX / name)
    return DefaultFrameNormalizer().normalize(raw)


def test_canonical_fixture_has_no_drift():
    scene = load("two_shot_dialogue.yaml")
    assert scene.scene_id == "two_shot_dialogue"
    assert scene.drift_tags == []
    assert scene.actors[0].hull.transform.position[0] == -0.7


def test_z_up_feet_left_handed():
    raw = {
        "scene_id": "converted",
        "frame": {"up": "z_up", "handedness": "left", "units": "feet"},
        "actors": [{"id": "a", "position": [1, 2, 3], "height": 6, "radius": 1}],
        "shots": [{"id": "s", "camera": {"position": [0, -10, 5], "look_at": [0, 0, 5]}}],
    }
    scene = DefaultFrameNormalizer().normalize(raw)
    # z_up: (x, y, z) -> (x, z, -y); left: negate x; feet: * 0.3048
    x, y, z = scene.actors[0].hull.transform.position
    assert abs(x - (-1 * 0.3048)) < 1e-9
    assert abs(y - (3 * 0.3048)) < 1e-9
    assert abs(z - (-2 * 0.3048)) < 1e-9
    assert "axis:z_up_to_y_up" in scene.drift_tags
    assert "handedness:left_to_right" in scene.drift_tags
    assert "units:feet_to_meters" in scene.drift_tags
    assert abs(scene.actors[0].hull.height - 6 * 0.3048) < 1e-9

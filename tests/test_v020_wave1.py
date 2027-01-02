"""0.2.0 wave 1: IR upcast, timing, kinematics, planar mirror optics, contacts gate."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from scene2render.factory import build_pipeline
from scene2render.gates.contacts import ContactsGate
from scene2render.gates.engine import GateEngine
from scene2render.ir import migrations
from scene2render.ir.timing import (
    BeatMarker,
    TimingSpec,
    ease_in,
    ease_out,
    extract_beat_markers,
    interpolate,
    linear,
    smoothstep,
)
from scene2render.solvers.disocclusion import DepthIdDisocclusionSolver
from scene2render.solvers.kinematics_sim import (
    Body,
    DeterministicKinematicsSolver,
    KinematicsSolver,
    max_reach_for_height,
)
from scene2render.solvers.optics_ray import (
    OpticsRaySolver,
    PlanarMirror,
    PlanarOpticsRaySolver,
    mirror_from_hull,
)

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures"
GOLDEN = ROOT / "fixtures"
MOM_CHILD = GOLDEN / "mom_and_child.yaml"
WHIP = GOLDEN / "whip_pan_disocclusion.yaml"
MIRROR = GOLDEN / "mirror_reflection_optics.yaml"


def _load_script():
    path = ROOT / "schemas" / "migrations" / "upcast_ir.py"
    spec = importlib.util.spec_from_file_location("upcast_ir_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ingest(path: Path):
    return build_pipeline().ingest(path)


# --- upcast -----------------------------------------------------------------


def test_upcast_v01_to_v02_is_lossless_and_adds_timing_defaults():
    doc = {
        "schema_version": "0.1",
        "scene_id": "demo",
        "frame": {"up": "y_up", "handedness": "right", "units": "meters", "time_units": "seconds"},
        "actors": [{"id": "a", "position": [0, 0, 0]}],
        "shots": [{"id": "s", "camera": {"position": [0, 1, 3], "look_at": [0, 1, 0]}}],
        "dialogue": [{"speaker": "a", "text": "hello", "start_frame": 0, "end_frame": 4}],
    }
    before = copy.deepcopy(doc)
    out = migrations.upcast(doc)
    assert doc == before
    assert out["schema_version"] == "0.2"
    assert out["timing"] == {"shutter_angle_deg": 180.0, "beat_markers": []}
    stripped = {k: v for k, v in out.items() if k != "timing"}
    stripped["schema_version"] = "0.1"
    assert stripped == before


def test_upcast_v02_is_idempotent_and_keeps_existing_timing():
    doc = {"schema_version": "0.1", "scene_id": "demo", "timing": {"shutter_angle_deg": 90.0}}
    once = migrations.upcast(doc)
    assert once["timing"] == {"shutter_angle_deg": 90.0, "beat_markers": []}
    twice = migrations.upcast(once)
    assert twice == once
    assert twice is not once


def test_upcast_draft_behavior_is_preserved_and_can_chain_to_v02():
    draft = {"id": "demo", "actors": [], "shots": []}
    assert migrations.upcast(draft)["schema_version"] == "0.1"
    chained = migrations.upcast(draft, target="0.2")
    assert chained["schema_version"] == "0.2"
    assert chained["scene_id"] == "demo"
    assert chained["timing"]["shutter_angle_deg"] == 180.0
    assert migrations.upcast({"schema_version": "0.1"}, target="0.1")["schema_version"] == "0.1"
    with pytest.raises(migrations.UpcastError):
        migrations.upcast({"schema_version": "9.9"})
    with pytest.raises(migrations.UpcastError):
        migrations.upcast({"schema_version": "0.2"}, target="0.1")


def test_upcast_script_wraps_package_migrations(tmp_path):
    mod = _load_script()
    assert mod.upcast is migrations.upcast
    src = tmp_path / "in.json"
    dst = tmp_path / "out.json"
    src.write_text(json.dumps({"schema_version": "0.1", "scene_id": "demo"}), encoding="utf-8")
    assert mod.main([str(src), str(dst)]) == 0
    out = json.loads(dst.read_text(encoding="utf-8"))
    assert out["schema_version"] == "0.2"
    assert out["timing"]["beat_markers"] == []
    assert mod.main([str(src), "--to", "0.1"]) == 0


def test_normalizer_accepts_upcast_v02_documents():
    raw = yaml.safe_load(MOM_CHILD.read_text(encoding="utf-8"))
    up = migrations.upcast(raw)
    assert up["schema_version"] == "0.2"
    from scene2render.ir.normalizer import DefaultFrameNormalizer

    scene = DefaultFrameNormalizer().normalize(up)
    assert scene.schema_version == "0.2"
    assert [a.id for a in scene.actors] == ["mom", "child"]


# --- timing -----------------------------------------------------------------


def test_timing_spec_shutter_and_exposure_math():
    t = TimingSpec(fps=24.0)
    assert t.shutter_angle_deg == 180.0
    assert t.shutter_fraction == pytest.approx(0.5)
    assert t.exposure_s == pytest.approx(1.0 / 48.0)
    narrow = TimingSpec(fps=25.0, shutter_angle_deg=90.0)
    assert narrow.shutter_fraction == pytest.approx(0.25)
    assert narrow.exposure_s == pytest.approx(0.01)
    lo, hi = t.exposure_window(24)
    assert (lo + hi) / 2 == pytest.approx(1.0)
    assert hi - lo == pytest.approx(t.exposure_s)
    with pytest.raises(ValueError):
        TimingSpec(fps=0)
    with pytest.raises(ValueError):
        TimingSpec(shutter_angle_deg=361)
    assert TimingSpec.from_mapping({"shutter_angle_deg": 270}, fps=30).exposure_s == pytest.approx(0.025)


def test_interpolation_curves():
    for fn in (linear, smoothstep, ease_in, ease_out):
        assert fn(0.0) == pytest.approx(0.0)
        assert fn(1.0) == pytest.approx(1.0)
        assert fn(-1.0) == pytest.approx(0.0)
        assert fn(2.0) == pytest.approx(1.0)
    assert linear(0.25) == pytest.approx(0.25)
    assert smoothstep(0.5) == pytest.approx(0.5)
    assert ease_in(0.5) == pytest.approx(0.25)
    assert ease_out(0.5) == pytest.approx(0.75)
    assert ease_in(0.25) < linear(0.25) < ease_out(0.25)
    assert interpolate(0.0, 10.0, 0.5, "ease_in") == pytest.approx(2.5)
    with pytest.raises(ValueError):
        interpolate(0, 1, 0.5, "bounce")


def test_beat_markers_from_mom_and_child():
    scene = _ingest(MOM_CHILD)
    markers = extract_beat_markers(scene)
    kinds = [m.kind for m in markers]
    assert kinds.count("dialogue") == 3
    assert kinds.count("interaction") == 2
    assert kinds.count("cut") == 1
    cut = next(m for m in markers if m.kind == "cut")
    assert cut.frame == 24 and cut.shot_id == "closer_child"
    first = markers[0]
    assert first.kind == "dialogue" and first.actor_id == "mom" and first.frame == 0
    handoff = next(m for m in markers if m.kind == "interaction" and m.label == "hand_off:toy_cup")
    assert handoff.frame == 2 and handoff.actor_id == "mom"
    hold = next(m for m in markers if m.label == "hold:toy_cup")
    assert hold.frame == 24 and hold.shot_id == "closer_child"
    assert [m.frame for m in markers] == sorted(m.frame for m in markers)
    assert all(m.time_s == pytest.approx(m.frame / 24.0) for m in markers)
    with_audio = extract_beat_markers(scene, timing={"beat_markers": [{"kind": "audio", "frame": 12, "label": "clap"}]})
    audio = [m for m in with_audio if m.kind == "audio"]
    assert len(audio) == 1 and audio[0].label == "clap" and audio[0].time_s == pytest.approx(0.5)
    with pytest.raises(ValueError):
        BeatMarker(0, 0.0, "music")


def test_whip_fixture_declares_timing_metadata():
    raw = yaml.safe_load(WHIP.read_text(encoding="utf-8"))
    spec = TimingSpec.from_mapping(raw["timing"])
    assert spec.shutter_angle_deg == 180.0
    assert spec.exposure_s == pytest.approx(1.0 / 48.0)


# --- import isolation -------------------------------------------------------


def test_ir_package_never_imports_solvers():
    ir_dir = ROOT / "src" / "scene2render" / "ir"
    files = sorted(ir_dir.glob("*.py"))
    assert files
    offenders = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names = [mod] + [f"{mod}.{a.name}" for a in node.names]
                if node.level and mod == "solvers":
                    names.append("scene2render.solvers")
            for name in names:
                if name == "solvers" or name.startswith("solvers.") or "scene2render.solvers" in name:
                    offenders.append(f"{path.name}: {name}")
    assert offenders == []


def test_ir_import_does_not_load_solvers_at_runtime():
    import subprocess
    import sys

    code = (
        "import sys, scene2render.ir, scene2render.ir.models, scene2render.ir.normalizer, "
        "scene2render.ir.timing, scene2render.ir.migrations, scene2render.ir.visibility; "
        "bad = [m for m in sys.modules if m.startswith('scene2render.solvers')]; "
        "print(len(bad)); sys.exit(1 if bad else 0)"
    )
    env_path = str(ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": env_path, "PATH": ""},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


# --- kinematics -------------------------------------------------------------


def test_kinematics_reach_clamping():
    solver = DeterministicKinematicsSolver()
    assert isinstance(solver, KinematicsSolver)
    reach = max_reach_for_height(1.7)
    assert reach == pytest.approx(1.7 * 0.44)
    shoulder = (0.0, 1.4, 0.0)
    near, clamped = solver.clamp_reach(shoulder, (0.2, 1.2, 0.1), reach)
    assert not clamped and near == (0.2, 1.2, 0.1)
    far, clamped = solver.clamp_reach(shoulder, (3.0, 1.4, 0.0), reach)
    assert clamped
    assert np.linalg.norm(np.array(far) - np.array(shoulder)) == pytest.approx(reach)
    assert far[0] > 0 and far[1] == pytest.approx(1.4)
    assert max_reach_for_height(1.05) < max_reach_for_height(1.68)


def test_kinematics_foot_plant():
    solver = DeterministicKinematicsSolver()
    assert solver.plant_feet((1.0, 0.4, -2.0)) == (1.0, 0.0, -2.0)
    assert solver.plant_feet((1.0, -0.3, -2.0)) == (1.0, 0.0, -2.0)
    scene = _ingest(FIX / "two_shot_dialogue.yaml")
    scene.actors[0].hull.transform.position = (-0.7, 0.5, 0.0)
    solved, notes = solver.solve(scene)
    assert solved.actors[0].hull.transform.position[1] == 0.0
    assert scene.actors[0].hull.transform.position[1] == 0.5
    assert any(n["code"] == "foot_planted" and n["id"] == "actor_a" for n in notes)


def test_kinematics_non_penetration_separation():
    solver = DeterministicKinematicsSolver()
    bodies = [
        Body("a", (0.0, 0.0, 0.0), 0.3),
        Body("b", (0.2, 0.0, 0.0), 0.3),
        Body("wall", (0.0, 0.0, 0.1), 0.2, movable=False),
    ]
    out, notes = solver.separate(bodies)
    pos = {b.id: b.position for b in out}
    assert pos["wall"] == (0.0, 0.0, 0.1)
    ids = sorted(pos)
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            ra = next(x.radius for x in bodies if x.id == a)
            rb = next(x.radius for x in bodies if x.id == b)
            d = np.hypot(pos[a][0] - pos[b][0], pos[a][2] - pos[b][2])
            assert d >= ra + rb - 1e-9
    assert notes

    scene = _ingest(FIX / "two_shot_dialogue.yaml")
    scene.actors[1].hull.transform.position = (-0.6, 0.0, 0.0)
    solved, notes = solver.solve(scene)
    a = solved.actor("actor_a").hull
    b = solved.actor("actor_b").hull
    d = np.hypot(a.transform.position[0] - b.transform.position[0], a.transform.position[2] - b.transform.position[2])
    assert d >= a.radius + b.radius - 1e-9
    again, _ = solver.solve(solved)
    assert again.actor("actor_a").hull.transform.position == a.transform.position


# --- optics ray -------------------------------------------------------------


def test_planar_reflection_law_and_virtual_image():
    solver = PlanarOpticsRaySolver()
    assert isinstance(solver, OpticsRaySolver)
    mirror = PlanarMirror(point=(0.0, 0.0, -2.0), normal=(0.0, 0.0, 1.0), half_width=2.0, half_height=1.5)
    d = (0.3, -0.2, -1.0)
    r = solver.reflect(d, mirror.normal)
    assert r == pytest.approx((0.3, -0.2, 1.0))
    assert solver.reflect(r, mirror.normal) == pytest.approx(d)
    virt = solver.virtual_image((0.6, 1.5, 0.4), mirror)
    assert virt == pytest.approx((0.6, 1.5, -4.4))
    assert mirror.signed_distance(virt) == pytest.approx(-mirror.signed_distance((0.6, 1.5, 0.4)))

    hit = solver.trace_reflection((-0.9, 1.45, 3.4), (0.6, 1.5, 0.4), mirror)
    assert hit.hits_mirror and hit.point is not None
    assert hit.point[2] == pytest.approx(-2.0)
    assert hit.incident_deg == pytest.approx(hit.reflected_deg)
    incoming = np.array(hit.point) - np.array([-0.9, 1.45, 3.4])
    outgoing = np.array([0.6, 1.5, 0.4]) - np.array(hit.point)
    n = np.array(mirror.normal)
    ai = np.degrees(np.arccos(abs(np.dot(incoming, n)) / np.linalg.norm(incoming)))
    ar = np.degrees(np.arccos(abs(np.dot(outgoing, n)) / np.linalg.norm(outgoing)))
    assert ai == pytest.approx(ar)
    # the reflected direction leaves at the same angle on the opposite side
    refl = np.array(hit.reflected_dir)
    assert np.dot(refl, n) > 0


def test_reflection_angle_is_clamped_near_grazing():
    solver = PlanarOpticsRaySolver(max_incidence_deg=80.0)
    mirror = PlanarMirror(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), half_width=100.0, half_height=100.0)
    hit = solver.trace_reflection((-50.0, 0.0, 0.5), (50.0, 0.0, 0.5), mirror)
    assert hit.clamped
    assert hit.incident_deg == pytest.approx(80.0)
    assert hit.reflected_deg == pytest.approx(80.0)
    assert not solver.visible_in_mirror((-50.0, 0.0, 0.5), (50.0, 0.0, 0.5), mirror)


def test_mirror_fixture_visibility():
    scene = _ingest(MIRROR)
    solver = PlanarOpticsRaySolver()
    mirrors = solver.mirrors_in_scene(scene)
    assert [m.id for m in mirrors] == ["wall_mirror"]
    mirror = mirrors[0]
    assert mirror.normal[2] == 1.0
    assert mirror.point[2] == pytest.approx(-1.98)
    rows = solver.visibility_report(scene, scene.shots[0])
    assert len(rows) == 1
    row = rows[0]
    assert row["direct"] and row["in_mirror"]
    assert row["incident_deg"] == pytest.approx(row["reflected_deg"])
    hull_mirror = mirror_from_hull(next(h for h in scene.hulls if h.id == "wall_mirror"))
    assert hull_mirror == mirror
    # behind the mirror, or outside its bounds, nothing is seen in it
    assert not solver.visible_in_mirror((0.0, 1.0, -3.0), (0.6, 1.5, 0.4), mirror)
    small = PlanarMirror(point=(5.0, 1.2, -1.98), normal=(0.0, 0.0, 1.0), half_width=0.1, half_height=0.1)
    assert not solver.visible_in_mirror((-0.9, 1.45, 3.4), (0.6, 1.5, 0.4), small)


# --- contacts ---------------------------------------------------------------


def _codes(scene):
    return sorted(f.code for f in ContactsGate().check(scene))


def test_contacts_catches_penetration_floating_and_overlap():
    base = _ingest(FIX / "two_shot_dialogue.yaml")
    sunk = copy.deepcopy(base)
    sunk.actors[0].hull.transform.position = (-0.7, -0.3, 0.0)
    assert "floor_penetration" in _codes(sunk)

    sunk_prop = copy.deepcopy(base)
    from scene2render.ir.models import Hull, Transform

    sunk_prop.hulls.append(Hull(id="crate", transform=Transform(position=(3.0, -0.5, 0.0)), size=(0.5, 0.5, 0.5)))
    assert "floor_penetration" in _codes(sunk_prop)

    floating = copy.deepcopy(base)
    floating.actors[1].hull.transform.position = (0.7, 0.6, 0.0)
    assert "floating_actor" in _codes(floating)

    overlap = copy.deepcopy(base)
    overlap.actors[1].hull.transform.position = (-0.6, 0.0, 0.0)
    assert "hull_overlap" in _codes(overlap)

    prop_overlap = copy.deepcopy(base)
    prop_overlap.hulls.append(Hull(id="crate", transform=Transform(position=(-0.7, 0.0, 0.05)), size=(0.5, 0.5, 0.5)))
    assert "hull_overlap" in _codes(prop_overlap)

    assert all(f.severity == "error" for f in ContactsGate().check(overlap))


def test_contacts_severity_override_and_tolerances():
    scene = _ingest(FIX / "two_shot_dialogue.yaml")
    scene.actors[1].hull.transform.position = (0.7, 0.6, 0.0)
    scene.severity_overrides["contacts"] = "warn"
    report = GateEngine([ContactsGate()]).run(scene)
    assert report.passed
    assert [f.severity for f in report.findings] == ["warn"]
    scene.severity_overrides["contacts"] = "allow_override"
    report = GateEngine([ContactsGate()]).run(scene)
    assert report.passed and report.findings[0].severity == "allow_override"

    tolerant = copy.deepcopy(scene)
    tolerant.severity_overrides.clear()
    tolerant.config.tolerances.contact_tolerance_m = 1.0
    assert _codes(tolerant) == []


def test_contacts_allows_clean_fixtures_and_held_props():
    pipe = build_pipeline()
    assert any(isinstance(g, ContactsGate) for g in pipe.gates.gates)
    paths = [
        FIX / "two_shot_dialogue.yaml",
        MOM_CHILD,
        GOLDEN / "dolly_reveal_optics.yaml",
        WHIP,
        MIRROR,
    ]
    for path in paths:
        scene = pipe.ingest(path)
        assert ContactsGate().check(scene) == [], path.name

    mom = pipe.ingest(MOM_CHILD)
    held = [i for i in mom.all_interactions() if i.kind in ("hold", "hand_off")]
    assert held and all(i.prop_id == "toy_cup" for i in held)
    # without the hold/hand_off, the cup resting against the actors is reported
    mom.interactions.clear()
    for shot in mom.shots:
        shot.interactions.clear()
    codes = _codes(mom)
    assert "hull_overlap" in codes


# --- fixtures ---------------------------------------------------------------


def test_whip_pan_fixture_has_high_disocclusion():
    scene = _ingest(WHIP)
    shot = scene.shots[0]
    assert shot.has_motion
    result = DepthIdDisocclusionSolver().solve_shot(scene, shot, 320, 180)
    assert result["stats"]["disoccluded_fraction"] > 0.3
    report = build_pipeline().gate(scene)
    assert report.passed
    assert not [f for f in report.findings if f.gate == "contacts"]


def test_new_fixtures_run_through_default_pipeline(tmp_path):
    pipe = build_pipeline()
    for path in (WHIP, MIRROR):
        scene = pipe.ingest(path)
        report = pipe.gate(scene)
        assert report.passed, path.name
        out = pipe.export(scene, report, tmp_path / path.stem)
        assert Path(out).is_dir()

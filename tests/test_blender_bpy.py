"""contract tests for the blender_bpy target exporter, with a mock bpy harness."""

from __future__ import annotations

import ast
import json
import math
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

from scene2render.cli import main
from scene2render.exporters.blender_bpy import BlenderBpyExporter, to_blender
from scene2render.exporters.bundle import sha256_file, verify_bundle
from scene2render.factory import build_pipeline
from scene2render.interfaces import TargetExporter
from scene2render.runtime.post_audit import DeterministicFrameAuditor

FIX = Path(__file__).resolve().parent / "fixtures"
ROOT = Path(__file__).resolve().parent.parent


def export_blender(out: Path, device: str | None = None, name: str = "two_shot_dialogue.yaml") -> Path:
    pipe = build_pipeline(device, target="blender_bpy")
    scene = pipe.ingest(FIX / name)
    report = pipe.gate(scene)
    return pipe.export(scene, report, out)


# ---------------------------------------------------------------- mock bpy


class _Socket:
    def __init__(self):
        self.default_value = None


class _Sockets(dict):
    def __missing__(self, key):
        self[key] = _Socket()
        return self[key]


class _Node:
    def __init__(self, kind):
        self.kind = kind
        self.inputs = _Sockets()
        self.outputs = _Sockets()


class _Nodes(list):
    def __init__(self):
        super().__init__([_Node("ShaderNodeOutputMaterial"), _Node("Principled BSDF"), _Node("Background")])

    def get(self, name):
        for n in self:
            if n.kind == name:
                return n
        return None

    def new(self, kind):
        n = _Node(kind)
        self.append(n)
        return n

    def remove(self, n):
        list.remove(self, n)


class _Links:
    def __init__(self):
        self.pairs = []

    def new(self, a, b):
        self.pairs.append((a, b))


class _Tree:
    def __init__(self):
        self.nodes = _Nodes()
        self.links = _Links()


class _Material:
    def __init__(self, name):
        self.name = name
        self.use_nodes = False
        self.node_tree = _Tree()
        self.diffuse_color = None


class _Data:
    def __init__(self, kind, name):
        self.kind = kind
        self.name = name
        self.materials = []


class _Object(dict):
    def __init__(self, name, data):
        super().__init__()
        self.name = name
        self.data = data
        self.location = (0.0, 0.0, 0.0)
        self.scale = (1.0, 1.0, 1.0)
        self.rotation_mode = "XYZ"
        self.rotation_quaternion = None
        self.hide_render = False


class _Collection(list):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def new(self, name, *args, **kwargs):
        item = _Material(name) if self.kind == "materials" else _Data(self.kind, name)
        if self.kind == "lights":
            item.type = kwargs.get("type", args[0] if args else "POINT")
        self.append(item)
        return item

    def remove(self, item, do_unlink=False):
        list.remove(self, item)

    def __getitem__(self, key):
        if isinstance(key, str):
            for item in self:
                if item.name == key:
                    return item
            raise KeyError(key)
        return list.__getitem__(self, key)


class _Objects(_Collection):
    def __init__(self, world):
        super().__init__("objects")
        self.world = world

    def new(self, name, data):
        obj = _Object(name, data)
        self.append(obj)
        return obj


class _Device:
    def __init__(self, name, kind):
        self.name = name
        self.type = kind
        self.use = False


class _CyclesPrefs:
    def __init__(self, kinds):
        self.kinds = list(kinds)
        self.compute_device_type = "NONE"
        self.devices = [_Device("CPU", "CPU")]

    def get_devices(self):
        self.devices = [_Device("CPU", "CPU")] + [_Device(k, k) for k in self.kinds]


class _Quat(tuple):
    pass


class _Matrix:
    def __init__(self, rows):
        self.rows = tuple(tuple(float(c) for c in r) for r in rows)

    def to_quaternion(self):
        return _Quat(sum(self.rows, ()))


class _Vector(tuple):
    def __new__(cls, v):
        return tuple.__new__(cls, tuple(float(c) for c in v))

    def to_track_quat(self, track, up):
        return _Quat(tuple(self))


class MockBpy:
    """Minimal stand-in for bpy and mathutils that records what the script does."""

    def __init__(self, gpu_kinds=()):
        self.gpu_kinds = tuple(gpu_kinds)
        self.renders = []
        self.bpy = types.ModuleType("bpy")
        self.mathutils = types.ModuleType("mathutils")
        self._build()

    def _build(self):
        bpy = self.bpy
        data = types.SimpleNamespace()
        data.meshes = _Collection("meshes")
        data.cameras = _Collection("cameras")
        data.lights = _Collection("lights")
        data.materials = _Collection("materials")
        data.worlds = _Collection("worlds")
        objects = _Objects(self)
        data.objects = objects
        collection = types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: None))
        cycles = types.SimpleNamespace(device="CPU", seed=0, samples=128, use_adaptive_sampling=True, use_denoising=True)
        render = types.SimpleNamespace(
            engine="BLENDER_EEVEE",
            filepath="",
            resolution_x=1920,
            resolution_y=1080,
            resolution_percentage=100,
            film_transparent=False,
            image_settings=types.SimpleNamespace(file_format="PNG", color_mode="RGBA"),
        )
        world = _Data("worlds", "world")
        world.use_nodes = True
        world.node_tree = _Tree()
        scene = types.SimpleNamespace(
            render=render,
            cycles=cycles,
            collection=collection,
            camera=None,
            world=world,
            view_settings=types.SimpleNamespace(view_transform="AgX", look="None", exposure=0.0, gamma=1.0),
        )
        # default cube, camera, light, as a fresh blender file has
        for name, kind in (("cube", "meshes"), ("Camera", "cameras"), ("light", "lights")):
            objects.append(_Object(name, getattr(data, kind).new(name)))
        prefs = _CyclesPrefs(self.gpu_kinds)
        context = types.SimpleNamespace(
            scene=scene,
            object=None,
            preferences=types.SimpleNamespace(addons={"cycles": types.SimpleNamespace(preferences=prefs)}),
        )
        self.scene = scene
        self.prefs = prefs

        mock = self

        def _add(kind, name_prefix, location, **attrs):
            d = getattr(data, "meshes").new(name_prefix)
            for k, v in attrs.items():
                setattr(d, k, v)
            obj = _Object(name_prefix, d)
            objects.append(obj)
            obj.location = tuple(location)
            context.object = obj
            return {"FINISHED"}

        ops = types.SimpleNamespace(
            mesh=types.SimpleNamespace(
                primitive_cube_add=lambda size=2.0, location=(0, 0, 0): _add("meshes", "cube", location, size=size),
                primitive_cylinder_add=lambda radius=1.0, depth=2.0, location=(0, 0, 0): _add("meshes", "cylinder", location, radius=radius, depth=depth),
                primitive_uv_sphere_add=lambda radius=1.0, location=(0, 0, 0): _add("meshes", "sphere", location, radius=radius),
            ),
            object=types.SimpleNamespace(),
            render=types.SimpleNamespace(render=lambda write_still=False: mock._render(write_still)),
        )
        bpy.data = data
        bpy.context = context
        bpy.ops = ops
        self.mathutils.Matrix = _Matrix
        self.mathutils.Vector = _Vector

    def _render(self, write_still):
        s = self.scene
        subjects = {}
        for o in self.bpy.data.objects:
            if "s2r_subject" in o and not o.hide_render:
                subjects.setdefault(o["s2r_subject"], o.data.materials[0].name if o.data.materials else None)
        self.renders.append({
            "filepath": s.render.filepath,
            "write_still": write_still,
            "camera": s.camera.name if s.camera is not None else None,
            "resolution": (s.render.resolution_x, s.render.resolution_y),
            "engine": s.render.engine,
            "device": s.cycles.device,
            "subjects": subjects,
        })
        if write_still:
            Path(s.render.filepath).write_bytes(b"mock-png")
        return {"FINISHED"}

    def run(self, script: Path, argv_tail: list[str]):
        saved = {k: sys.modules.get(k) for k in ("bpy", "mathutils")}
        saved_argv = sys.argv
        sys.modules["bpy"] = self.bpy
        sys.modules["mathutils"] = self.mathutils
        sys.argv = [str(script), "--", *argv_tail]
        try:
            ns = {"__name__": "__main__", "__file__": str(script)}
            exec(compile(script.read_text(encoding="utf-8"), str(script), "exec"), ns)
        finally:
            sys.argv = saved_argv
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        return self


def run_mock(bundle: Path, out: Path, device: str | None = None, gpu_kinds=()) -> MockBpy:
    tail = ["--payload", "scene_payload.json", "--out", str(out)]
    if device:
        tail += ["--device", device]
    return MockBpy(gpu_kinds).run(bundle / "blender" / "render_scene.py", tail)


# ---------------------------------------------------------------- tier 1


def test_exporter_is_target_exporter():
    assert issubclass(BlenderBpyExporter, TargetExporter)
    assert BlenderBpyExporter().capabilities()["camera_extrinsics"] == "exact"


def test_bundle_layout_and_offline_verify(tmp_path):
    bundle = export_blender(tmp_path)
    assert bundle.name == "two_shot_dialogue.blender_bpy.bundle"
    for rel in (
        "manifest.json",
        "ir.scene.json",
        "parity_report.json",
        "blender/scene_payload.json",
        "blender/render_scene.py",
        "renders/two_shot_id.png",
        "renders/two_shot_render.png",
        "renders/ots_a_id.png",
        "telemetry/gate_log.ndjson",
    ):
        assert (bundle / rel).is_file(), rel
    result = verify_bundle(bundle)
    assert result["ok"], result
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["target"] == "blender_bpy"
    assert manifest["license"]["id"] == "CC-BY-4.0"
    assert manifest["signatures"][0]["alg"] == "hmac-sha256"
    listed = {f["path"] for f in manifest["files"]}
    assert {"blender/scene_payload.json", "blender/render_scene.py", "renders/two_shot_id.png"} <= listed
    assert DeterministicFrameAuditor().audit_frames(bundle, bundle / "renders").passed


def test_tampered_script_fails_verify(tmp_path):
    bundle = export_blender(tmp_path)
    p = bundle / "blender" / "render_scene.py"
    p.write_bytes(p.read_bytes() + b"# x\n")
    assert not verify_bundle(bundle)["ok"]


def test_export_is_deterministic(tmp_path):
    a = export_blender(tmp_path / "a", "cuda")
    b = export_blender(tmp_path / "b", "cuda")
    for rel in ("blender/scene_payload.json", "blender/render_scene.py", "renders/two_shot_id.png", "parity_report.json"):
        assert sha256_file(a / rel) == sha256_file(b / rel), rel


def test_payload_is_blender_z_up(tmp_path):
    bundle = export_blender(tmp_path)
    payload = json.loads((bundle / "blender" / "scene_payload.json").read_text(encoding="utf-8"))
    assert payload["coordinates"]["up_axis"] == "z"
    assert payload["coordinates"]["handedness"] == "right"
    assert to_blender((1.0, 2.0, 3.0)) == [1.0, -3.0, 2.0]
    subs = {s["id"]: s for s in payload["subjects"]}
    assert set(subs) == {"actor_a", "actor_b"}
    assert subs["actor_a"]["base_position"] == [-0.7, 0.0, 0.0]
    assert subs["actor_a"]["shape"] == "capsule"
    assert subs["actor_a"]["bounds"]["min"][2] == 0.0 and subs["actor_a"]["bounds"]["max"][2] == 1.7
    shots = {s["shot_id"]: s for s in payload["shots"]}
    assert list(shots) == ["two_shot", "ots_a"]
    cam = shots["two_shot"]["camera"]
    assert cam["location"] == [0.0, -4.2, 1.5]
    m = cam["rotation_matrix"]
    # columns are orthonormal and right-handed (det +1)
    cols = [[m[r][c] for r in range(3)] for c in range(3)]
    for c in cols:
        assert math.isclose(sum(x * x for x in c), 1.0, abs_tol=1e-5)
    det = (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )
    assert math.isclose(det, 1.0, abs_tol=1e-5)
    # local -Z is the view direction: from camera toward look_at
    fwd = shots["two_shot"]["camera"]["forward"]
    assert [-m[r][2] for r in range(3)] == pytest.approx(fwd, abs=1e-6)
    assert cam["sensor_fit"] == "HORIZONTAL" and cam["sensor_width_mm"] == 36.0
    expected_focal = 18.0 / (math.tan(math.radians(20.0)) * (16.0 / 9.0))
    assert cam["focal_length_mm"] == pytest.approx(expected_focal, abs=1e-5)
    assert cam["resolution"] == {"width": 320, "height": 180}
    assert len(payload["gaze_markers"]) == 2
    assert len(payload["lights"]) == 3
    assert payload["render"]["device"] == "auto"


def test_emitted_script_parses(tmp_path):
    bundle = export_blender(tmp_path)
    ast.parse((bundle / "blender" / "render_scene.py").read_text(encoding="utf-8"))


def test_mock_bpy_builds_scene_and_renders_every_shot(tmp_path):
    bundle = export_blender(tmp_path)
    mock = run_mock(bundle, tmp_path / "out", gpu_kinds=("OPTIX", "CUDA"))
    scene = mock.scene
    assert scene.render.engine == "CYCLES"
    assert scene.cycles.seed == 0
    assert scene.cycles.use_adaptive_sampling is False
    assert scene.cycles.device == "GPU"
    assert mock.prefs.compute_device_type == "OPTIX"
    names = [o.name for o in mock.bpy.data.objects]
    assert "cube" not in names and "light" not in names
    subjects = {o["s2r_subject"] for o in mock.bpy.data.objects if "s2r_subject" in o}
    assert subjects == {"actor_a", "actor_b"}
    assert {"gaze_actor_a", "gaze_actor_b"} <= set(names)
    assert {"key", "fill", "rim"} <= set(names)
    files = [Path(r["filepath"]).name for r in mock.renders]
    assert files == ["two_shot_render.png", "two_shot_id.png", "ots_a_render.png", "ots_a_id.png"]
    assert all(r["write_still"] for r in mock.renders)
    assert [r["camera"] for r in mock.renders] == ["cam_two_shot", "cam_two_shot", "cam_ots_a", "cam_ots_a"]
    assert all(r["resolution"] == (320, 180) for r in mock.renders)
    id_render = mock.renders[1]
    assert id_render["subjects"] == {"actor_a": "id_actor_a", "actor_b": "id_actor_b"}
    assert mock.renders[0]["subjects"] == {"actor_a": "lit_actor_a", "actor_b": "lit_actor_b"}
    for f in files:
        assert (tmp_path / "out" / f).is_file()
    cams = {c.name: c for c in mock.bpy.data.cameras}
    payload = json.loads((bundle / "blender" / "scene_payload.json").read_text(encoding="utf-8"))
    want = {s["shot_id"]: s["camera"] for s in payload["shots"]}
    assert cams["cam_two_shot"].lens == pytest.approx(want["two_shot"]["focal_length_mm"])
    assert cams["cam_two_shot"].sensor_width == 36.0
    cam_obj = next(o for o in mock.bpy.data.objects if o.name == "cam_two_shot")
    assert tuple(cam_obj.location) == (0.0, -4.2, 1.5)
    assert cam_obj.rotation_mode == "QUATERNION"
    receipt = json.loads((tmp_path / "out" / "render_device.json").read_text(encoding="utf-8"))
    assert receipt["used_device"] == "OPTIX" and receipt["requested_device"] == "auto"


@pytest.mark.parametrize(
    "device, gpu_kinds, used, cycles_device",
    [
        ("auto", ("CUDA",), "CUDA", "GPU"),
        ("auto", (), "CPU", "CPU"),
        ("cuda", ("OPTIX",), "CPU", "CPU"),
        ("cuda", ("CUDA",), "CUDA", "GPU"),
        ("optix", ("OPTIX", "CUDA"), "OPTIX", "GPU"),
        ("optix", ("CUDA",), "CUDA", "GPU"),
        ("cpu", ("OPTIX", "CUDA"), "CPU", "CPU"),
    ],
)
def test_mock_bpy_device_selection_and_cpu_fallback(tmp_path, device, gpu_kinds, used, cycles_device):
    bundle = export_blender(tmp_path, device)
    mock = run_mock(bundle, tmp_path / "out", gpu_kinds=gpu_kinds)
    assert mock.scene.cycles.device == cycles_device
    receipt = json.loads((tmp_path / "out" / "render_device.json").read_text(encoding="utf-8"))
    assert receipt["used_device"] == used
    assert receipt["requested_device"] == device


def test_parity_receipts_are_honest(tmp_path):
    for device, gpu_status in (("auto", "approximated"), ("cuda", "approximated"), ("optix", "approximated"), ("cpu", "dropped")):
        bundle = export_blender(tmp_path / device, device)
        parity = json.loads((bundle / "parity_report.json").read_text(encoding="utf-8"))
        assert parity["target"] == "blender_bpy"
        status = {e["capability"]: e["status"] for e in parity["entries"]}
        assert status["camera_extrinsics"] == "exact"
        assert status["lens_focal_length"] == "exact"
        assert status["subject_placement"] == "exact"
        assert status["gpu_cycles_acceleration"] == gpu_status
        assert status["rig_skeleton_skinning"] == "approximated"
        assert status["interactive_timeline_slots"] == "dropped"
        for e in parity["entries"]:
            assert e["status"] in {"exact", "approximated", "dropped"}
            assert e["provenance"] in {"measured", "computed", "estimated", "downgraded"}
            assert 0.0 <= e["confidence"] <= 1.0
            assert e["note"]
        payload = json.loads((bundle / "blender" / "scene_payload.json").read_text(encoding="utf-8"))
        assert payload["render"]["device"] == device


def test_cli_blender_bpy_cuda_json_and_telemetry(tmp_path):
    log = tmp_path / "events.jsonl"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["AED_TELEMETRY_PATH"] = str(log)
    proc = subprocess.run(
        [sys.executable, "-m", "scene2render", "export", str(FIX / "two_shot_dialogue.yaml"), "--target", "blender_bpy",
         "--device", "cuda", "-o", str(tmp_path / "dist"), "--json"],
        capture_output=True, timeout=120, env=env,
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    bundle = Path(out["bundle"])
    assert bundle.name == "two_shot_dialogue.blender_bpy.bundle"
    payload = json.loads((bundle / "blender" / "scene_payload.json").read_text(encoding="utf-8"))
    assert payload["render"]["device"] == "cuda"
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 1
    assert records[0]["cmd"] == "scene2render export" and records[0]["exit_code"] == 0


def test_cli_blender_default_device_is_auto(tmp_path, capsys):
    assert main(["export", str(FIX / "two_shot_dialogue.yaml"), "--target", "blender_bpy", "-o", str(tmp_path), "--json"]) == 0
    bundle = Path(json.loads(capsys.readouterr().out)["bundle"])
    payload = json.loads((bundle / "blender" / "scene_payload.json").read_text(encoding="utf-8"))
    assert payload["render"]["device"] == "auto"


def test_cli_blender_unknown_device_is_error(tmp_path, capsys):
    assert main(["export", str(FIX / "two_shot_dialogue.yaml"), "--target", "blender_bpy", "--device", "mps", "-o", str(tmp_path)]) == 2


# ---------------------------------------------------------------- tier 2


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("blender") is None, reason="blender is not installed")
def test_headless_blender_renders_and_audits(tmp_path):
    bundle = export_blender(tmp_path, "cpu")
    out = tmp_path / "blender_out"
    script = bundle / "blender" / "render_scene.py"
    proc = subprocess.run(
        ["blender", "--background", "--python", str(script), "--", "--payload", "scene_payload.json", "--out", str(out), "--device", "cpu"],
        cwd=script.parent, capture_output=True, timeout=900,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")[-2000:]
    for shot in ("two_shot", "ots_a"):
        assert (out / f"{shot}_render.png").is_file()
        assert (out / f"{shot}_id.png").is_file()
    report = DeterministicFrameAuditor().audit_frames(bundle, out)
    assert report.passed, report.to_dict()

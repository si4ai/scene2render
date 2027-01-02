"""contract tests for the resolve_fusion target exporter, with a pure-Python lua-table reader."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from scene2render.cli import main
from scene2render.exporters.bundle import sha256_file, verify_bundle
from scene2render.exporters.resolve_fusion import ResolveFusionExporter
from scene2render.factory import TARGETS, build_pipeline
from scene2render.interfaces import TargetExporter

FIX = Path(__file__).resolve().parent / "fixtures"
SHOTS = ("two_shot", "ots_a")
BS = chr(92)


def export_rf(out: Path, name: str = "two_shot_dialogue.yaml", **opts) -> Path:
    pipe = build_pipeline(target="resolve_fusion")
    scene = pipe.ingest(FIX / name)
    report = pipe.gate(scene)
    return pipe.export(scene, report, out, **opts)


# ---------------------------------------------------------------- lua-table reader


class LuaTableError(ValueError):
    pass


_TOKEN = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<comment>--[^\n]*)
  | (?P<string>"(?:\\.|[^"\\])*")
  | (?P<number>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)
  | (?P<name>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<sym>[{}()\[\]=,;])
    """,
    re.VERBOSE,
)


def tokenize(text: str) -> list[tuple[str, str]]:
    out = []
    i = 0
    while i < len(text):
        m = _TOKEN.match(text, i)
        if m is None:
            raise LuaTableError(f"unexpected character at offset {i}")
        i = m.end()
        kind = m.lastgroup
        if kind in ("ws", "comment"):
            continue
        out.append((kind, m.group()))
    return out


class _Parser:
    def __init__(self, tokens):
        self.toks = tokens
        self.i = 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else (None, None)

    def take(self, value=None, kind=None):
        k, v = self.peek()
        if k is None or (value is not None and v != value) or (kind is not None and k != kind):
            raise LuaTableError(f"expected {value or kind}, got {v}")
        self.i += 1
        return v

    def value(self):
        k, v = self.peek()
        if v == "{":
            return self.table()
        if k == "name" and v == "ordered":
            self.take("ordered")
            self.take("(")
            self.take(")")
            table = self.table()
            table["__ordered__"] = True
            return table
        if k == "name":
            self.take(kind="name")
            if self.peek()[1] == "{":  # constructor call such as FuID { "x" }
                table = self.table()
                table["__call__"] = v
                return table
            if v in ("true", "false"):
                return v == "true"
            if v == "nil":
                return None
            raise LuaTableError(f"unexpected name {v}")
        if k == "number":
            self.take(kind="number")
            return float(v) if any(c in v for c in ".eE") else int(v)
        if k == "string":
            self.take(kind="string")
            return json.loads(v)
        raise LuaTableError(f"unexpected token {v}")

    def table(self):
        self.take("{")
        table: dict = {}
        array_index = 1
        while self.peek()[1] != "}":
            k, v = self.peek()
            if v == "[":
                self.take("[")
                key = self.value()
                self.take("]")
                self.take("=")
                table[key] = self.value()
            elif k == "name" and self.i + 1 < len(self.toks) and self.toks[self.i + 1][1] == "=":
                self.take(kind="name")
                self.take("=")
                table[v] = self.value()
            else:
                table[array_index] = self.value()
                array_index += 1
            if self.peek()[1] in (",", ";"):
                self.i += 1
        self.take("}")
        return table


def check_balanced(text: str) -> None:
    depth = {"{": 0, "(": 0}
    pairs = {"}": "{", ")": "("}
    in_str = False
    esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == BS:
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in depth:
            depth[ch] += 1
        elif ch in pairs:
            depth[pairs[ch]] -= 1
            if depth[pairs[ch]] < 0:
                raise LuaTableError("unbalanced closing bracket")
    if in_str or depth["{"] or depth["("]:
        raise LuaTableError("unbalanced brackets or string")


def parse_lua_table(text: str) -> dict:
    """parse a named or bare lua table and require fully consumed input."""
    check_balanced(text)
    p = _Parser(tokenize(text))
    root_name = p.take(kind="name") if p.peek()[0] == "name" else None
    root = p.table()
    if p.i != len(p.toks):
        raise LuaTableError("trailing tokens")
    return {"__root__": root_name, **root}


def input_value(tool: dict, key: str, default=0):
    return tool["Inputs"].get(key, {"Value": default})["Value"]


def links(tools: dict) -> list[tuple[str, str, str]]:
    out = []
    for name, tool in tools.items():
        if name == "__ordered__":
            continue
        for key, inp in (tool.get("Inputs") or {}).items():
            if isinstance(inp, dict) and "SourceOp" in inp:
                out.append((name, key, inp["SourceOp"]))
    return out


def check_comp(text: str, shot: dict, manifest: dict) -> dict:
    """validate one .comp against its fusion_manifest shot record; return the tools."""
    doc = parse_lua_table(text)
    assert doc["__root__"] == "Composition"
    assert doc["CurrentTime"] == 0
    assert doc["RenderRange"] == {1: shot["frame_range"][0], 2: shot["frame_range"][1]}
    tools = doc["Tools"]
    assert tools.get("__ordered__") is True
    names = {n for n in tools if n != "__ordered__"}
    assert names == {n["name"] for n in shot["nodes"]}
    for n in shot["nodes"]:
        assert tools[n["name"]]["__call__"] == n["type"]
    for required, kind in (("Camera3D1", "Camera3D"), ("Merge3D1", "Merge3D"), ("Renderer3D1", "Renderer3D"), ("Saver1", "Saver")):
        assert tools[required]["__call__"] == kind

    found = links(tools)
    for _, _, src in found:
        assert src in names, f"dangling reference {src}"
    got = sorted(found)
    want = sorted((c["to"], c["to_input"], c["from"]) for c in shot["connections"])
    assert got == want

    merged = {src for dst, _, src in found if dst == "Merge3D1"}
    assert "Camera3D1" in merged
    for sub in manifest["subjects"]:
        assert sub["node"] in names
        assert tools[sub["node"]]["__call__"] == "Shape3D"
        assert sub["node"] in merged
        for axis, v in zip("XYZ", sub["center"]):
            assert input_value(tools[sub["node"]], f"Transform3DOp.Translate.{axis}") == pytest.approx(v, abs=1e-6)
    subject_ids = {s["id"] for s in manifest["subjects"]}
    for sid in shot["shot_subjects"]:
        assert sid in subject_ids
        assert f"Shape3D_{sid}" in names

    cam = shot["camera"]
    camera = tools["Camera3D1"]
    for axis, v in zip("XYZ", cam["position"]):
        assert input_value(camera, f"Transform3DOp.Translate.{axis}") == pytest.approx(v, abs=1e-6)
    for axis, v in zip("XYZ", cam["rotation_deg"]):
        assert input_value(camera, f"Transform3DOp.Rotate.{axis}") == pytest.approx(v, abs=1e-6)
    assert input_value(camera, "FLength") == pytest.approx(cam["focal_length_mm"], abs=1e-6)
    assert input_value(camera, "AoV") == pytest.approx(cam["fov_x_deg"], abs=1e-6)
    assert any(dst == "Renderer3D1" and src == "Merge3D1" for dst, _, src in found)
    assert any(dst == "Saver1" and src == "Renderer3D1" for dst, _, src in found)
    loaders = [n for n in names if tools[n]["__call__"] == "Loader"]
    assert len(loaders) == 3
    return tools


# ---------------------------------------------------------------- tests


def test_exporter_is_target_exporter():
    assert issubclass(ResolveFusionExporter, TargetExporter)
    assert "resolve_fusion" in TARGETS
    caps = ResolveFusionExporter().capabilities()
    assert caps["camera_extrinsics"] == "exact"
    assert caps["rig_skeleton_skinning"] == "dropped"


def test_bundle_layout_and_offline_verify(tmp_path):
    bundle = export_rf(tmp_path)
    assert bundle.name == "two_shot_dialogue.resolve_fusion.bundle"
    for rel in (
        "manifest.json",
        "ir.scene.json",
        "parity_report.json",
        "fusion/two_shot.comp",
        "fusion/ots_a.comp",
        "fusion/fusion_manifest.json",
        "telemetry/gate_log.ndjson",
        *(f"renders/{s}_{k}.png" for s in SHOTS for k in ("id", "depth", "normal", "contact_sheet")),
    ):
        assert (bundle / rel).is_file(), rel
    result = verify_bundle(bundle)
    assert result["ok"], result
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["target"] == "resolve_fusion"
    assert manifest["license"]["id"] == "CC-BY-4.0"
    assert manifest["signatures"][0]["alg"] == "hmac-sha256"
    listed = {f["path"] for f in manifest["files"]}
    assert {"fusion/two_shot.comp", "fusion/fusion_manifest.json", "renders/ots_a_id.png"} <= listed


@pytest.mark.parametrize("rel", ["fusion/two_shot.comp", "fusion/fusion_manifest.json", "renders/ots_a_id.png"])
def test_tamper_fails_verify(tmp_path, rel):
    bundle = export_rf(tmp_path)
    p = bundle / rel
    p.write_bytes(p.read_bytes() + b" ")
    assert not verify_bundle(bundle)["ok"]


def test_export_is_deterministic(tmp_path):
    a = export_rf(tmp_path / "a")
    b = export_rf(tmp_path / "b")
    rels = [p.relative_to(a).as_posix() for p in sorted(a.rglob("*")) if p.is_file() and p.name != "manifest.json"]
    assert rels
    for rel in rels:
        assert sha256_file(a / rel) == sha256_file(b / rel), rel
    # stat_block holds wall-clock timings, and the signature covers them
    strip = lambda m: {k: v for k, v in m.items() if k not in ("stat_block", "signatures")}  # noqa: E731
    ma = json.loads((a / "manifest.json").read_text(encoding="utf-8"))
    mb = json.loads((b / "manifest.json").read_text(encoding="utf-8"))
    assert strip(ma) == strip(mb)


def test_comp_files_parse_and_match_manifest(tmp_path):
    bundle = export_rf(tmp_path)
    manifest = json.loads((bundle / "fusion" / "fusion_manifest.json").read_text(encoding="utf-8"))
    assert manifest["shot_order"] == list(SHOTS)
    assert manifest["frame_rate"] == 24
    assert {s["id"] for s in manifest["subjects"]} == {"actor_a", "actor_b"}
    assert "Y-up" in manifest["coordinate_convention"]["fusion_3d"]
    for shot in manifest["shots"]:
        text = (bundle / shot["comp"]).read_text(encoding="utf-8")
        tools = check_comp(text, shot, manifest)
        assert shot["frame_range"] == [0, 47]
        assert shot["shot_subjects"]
        for loader in shot["loaders"]:
            clip = tools[loader["node"]]["Clips"][1]
            assert clip["__call__"] == "Clip"
            assert clip["Filename"] == "../" + loader["file"]
            assert (bundle / "fusion" / clip["Filename"]).resolve().is_file()
    two = manifest["shots"][0]["camera"]
    assert two["position"] == [0.0, 1.5, 4.2]
    assert two["rotation_deg"][0] == pytest.approx(-2.726311, abs=1e-5)
    assert two["focal_length_mm"] == pytest.approx(18.0 / math.tan(math.radians(20.0)) / (16 / 9), rel=1e-6)
    ots = manifest["shots"][1]["camera"]
    assert ots["position"] == [-1.5, 1.55, 2.0]
    assert ots["rotation_deg"][1] == pytest.approx(-47.726311, abs=1e-5)


def test_reader_rejects_broken_comps(tmp_path):
    bundle = export_rf(tmp_path)
    text = (bundle / "fusion" / "two_shot.comp").read_text(encoding="utf-8")
    manifest = json.loads((bundle / "fusion" / "fusion_manifest.json").read_text(encoding="utf-8"))
    shot = manifest["shots"][0]
    check_comp(text, shot, manifest)
    with pytest.raises(LuaTableError):
        parse_lua_table(text.rstrip()[:-1])
    with pytest.raises(LuaTableError):
        parse_lua_table(text + "}")
    with pytest.raises(AssertionError):
        check_comp(text.replace('SourceOp = "Merge3D1"', 'SourceOp = "Missing1"'), shot, manifest)
    with pytest.raises(AssertionError):
        check_comp(text.replace("Shape3D_actor_b = Shape3D", "Shape3D_actor_c = Shape3D"), shot, manifest)
    broken = re.sub(r"(FLength = Input \{\s*Value = )", r"\g<1>9", text)
    assert broken != text
    with pytest.raises(AssertionError):
        check_comp(broken, shot, manifest)


def test_reader_handles_nested_tables_and_strings():
    doc = parse_lua_table('Composition { A = ordered() { B = grp { Inputs = { ["x.Y"] = Input { Value = "a,}b", }, }, }, }, N = { 1, 2 } }')
    assert doc["A"]["B"]["Inputs"]["x.Y"]["Value"] == "a,}b"
    assert doc["A"]["__ordered__"] is True
    assert doc["N"] == {1: 1, 2: 2}


def test_parity_receipts_are_honest(tmp_path):
    bundle = export_rf(tmp_path)
    parity = json.loads((bundle / "parity_report.json").read_text(encoding="utf-8"))
    assert parity["target"] == "resolve_fusion"
    status = {e["capability"]: e["status"] for e in parity["entries"]}
    for cap in ("camera_extrinsics", "lens_focal_length", "subject_placement", "compositing_node_graph"):
        assert status[cap] == "exact"
    assert status["rig_skeleton_skinning"] == "dropped"
    assert status["gpu_cycles_acceleration"] == "dropped"
    assert status["interactive_timeline_slots"] == "approximated"
    for e in parity["entries"]:
        assert e["status"] in {"exact", "approximated", "dropped"}
        assert e["provenance"] in {"measured", "computed", "estimated", "downgraded"}
        assert 0.0 <= e["confidence"] <= 1.0
        assert e["note"]
    assert parity["summary"] == {"exact": 4, "approximated": 2, "dropped": 2}
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["stat_block"]["parity_dropped"] == 2


def test_cli_target_resolve_fusion_json_and_telemetry(tmp_path, capsys, monkeypatch):
    log = tmp_path / "tel.jsonl"
    monkeypatch.setenv("AED_TELEMETRY_PATH", str(log))
    args = ["export", str(FIX / "two_shot_dialogue.yaml"), "--target", "resolve_fusion", "-o", str(tmp_path / "o"), "--json"]
    assert main(args) == 0
    out = json.loads(capsys.readouterr().out)
    bundle = Path(out["bundle"])
    assert bundle.name == "two_shot_dialogue.resolve_fusion.bundle"
    assert out["quarantined"] is False
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 1
    assert events[0]["cmd"] == "scene2render export"
    assert events[0]["exit_code"] == 0
    assert main(["verify", str(bundle), "--json"]) == 0


def test_self_audit_passes(tmp_path, capsys):
    bundle = export_rf(tmp_path)
    assert main(["audit", "--bundle", str(bundle), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is True
    assert out["shots"] == list(SHOTS)


def test_custom_license_and_signing_key(tmp_path):
    key = tmp_path / "creator.key"
    key.write_bytes(b"synthetic-test-key")
    bundle = export_rf(tmp_path / "o", signing_key=str(key), license_id="LicenseRef-test")
    assert verify_bundle(bundle, signing_key=str(key))["ok"]
    assert not verify_bundle(bundle)["ok"]
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["license"]["id"] == "LicenseRef-test"

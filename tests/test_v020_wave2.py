"""Tests for 0.2.0 Wave 2: cache/disocclusion, lighting IBL, trust/redaction/Ed25519, neural_audit."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scene2render.cache.disocclusion import (
    POLICY_HYBRID_BUDGETED,
    POLICY_LOCK_TO_CACHE,
    POLICY_PER_SHOT_SYNTH,
    DisocclusionPolicyEngine,
    WorldCacheStore,
    hatch_unknown_zones,
)
from scene2render.cli import main as cli_main
from scene2render.errors import Scene2RenderError
from scene2render.exporters.bundle import verify_bundle
from scene2render.factory import build_pipeline
from scene2render.interfaces import PostAuditor
from scene2render.lighting import (
    IBLSpec,
    lighting_parity_entry,
    resolve_lighting_provenance,
)
from scene2render.runtime.neural_audit import (
    NeuralFrameAuditor,
    OnnxRuntimeBackend,
    select_execution_providers,
)
from scene2render.runtime.post_audit import FrameAuditor
from scene2render.trust import (
    ED25519_ALG,
    KeyRing,
    generate_ed25519_keypair,
    has_ed25519_support,
    redact_bundle,
)

ROOT = Path(__file__).resolve().parent.parent
TEST_FIX = Path(__file__).resolve().parent / "fixtures"
REPO_FIX = ROOT / "fixtures"


# ---------------------------------------------------------------------------
# 1. cache/disocclusion.py
# ---------------------------------------------------------------------------


def test_world_cache_store_separate_and_persistent(tmp_path: Path):
    store = WorldCacheStore(cache_dir=tmp_path / "cache")
    rgb = np.full((16, 24, 3), (40, 80, 120), dtype=np.uint8)
    cov = np.zeros((16, 24), dtype=np.uint8)
    cov[:, :12] = 255

    entry = store.put("shot_a_bg", rgb, cov, metadata={"frame": 0})
    assert entry.shape == (16, 24)
    assert store.has("shot_a_bg")
    assert store.keys() == ["shot_a_bg"]

    reloaded = WorldCacheStore(cache_dir=tmp_path / "cache")
    got = reloaded.get("shot_a_bg")
    assert got is not None
    assert np.array_equal(got.rgb, rgb)
    assert np.array_equal(got.coverage_mask, cov)
    assert got.metadata == {"frame": 0}


def test_disocclusion_policy_engine_all_three_policies():
    engine = DisocclusionPolicyEngine(default_budget_fraction=0.15)
    small_unknown = np.zeros((20, 20), dtype=np.uint8)
    small_unknown[:4, :10] = 255  # 40 / 400 = 0.10

    large_unknown = np.zeros((20, 20), dtype=np.uint8)
    large_unknown[:10, :10] = 255  # 100 / 400 = 0.25

    d_lock = engine.evaluate(POLICY_LOCK_TO_CACHE, small_unknown, cache_hit=True)
    assert d_lock.action == "reuse_cache"
    assert d_lock.budget_exceeded is False
    assert d_lock.unobserved_fraction == pytest.approx(0.10)

    d_synth = engine.evaluate(POLICY_PER_SHOT_SYNTH, large_unknown, cache_hit=False)
    assert d_synth.action == "synthesize_shot"
    assert d_synth.budget_exceeded is False

    d_hybrid_ok = engine.evaluate(POLICY_HYBRID_BUDGETED, small_unknown, cache_hit=True)
    assert d_hybrid_ok.action == "hybrid_inpaint"
    assert d_hybrid_ok.budget_exceeded is False
    assert d_hybrid_ok.budget_fraction == pytest.approx(0.15)

    d_hybrid_over = engine.evaluate(POLICY_HYBRID_BUDGETED, large_unknown, cache_hit=True)
    assert d_hybrid_over.action == "budget_exceeded_synth"
    assert d_hybrid_over.budget_exceeded is True

    with pytest.raises(Scene2RenderError):
        engine.evaluate("invalid_mode", small_unknown)


def test_hatch_unknown_zones_draws_diagonal_stripes_and_preserves_known():
    img = np.full((16, 16, 3), (10, 20, 30), dtype=np.uint8)
    unknown = np.zeros((16, 16), dtype=np.uint8)
    unknown[4:12, 4:12] = 255

    stripe = (255, 196, 0)
    bg = (36, 36, 44)
    hatched = hatch_unknown_zones(img, unknown, stripe_rgb=stripe, bg_rgb=bg, spacing=4, thickness=1)

    # Known region unchanged
    assert np.all(hatched[:4, :] == np.array([10, 20, 30], dtype=np.uint8))
    # Unknown region has both stripe and background colors
    region = hatched[4:12, 4:12]
    assert np.any(np.all(region == np.array(stripe, dtype=np.uint8), axis=-1))
    assert np.any(np.all(region == np.array(bg, dtype=np.uint8), axis=-1))
    # Diagonal pattern: (4, 4) -> (4+4)%4 == 0 -> stripe; (4, 5) -> 1 -> bg
    assert tuple(hatched[4, 4]) == stripe
    assert tuple(hatched[4, 5]) == bg

    engine = DisocclusionPolicyEngine()
    out_img, decision = engine.apply_to_image(img, unknown, POLICY_LOCK_TO_CACHE)
    assert out_img.shape == img.shape
    assert decision.unobserved_pixels == 64


# ---------------------------------------------------------------------------
# 2. lighting.py + parity_report.json integration
# ---------------------------------------------------------------------------


def test_lighting_provenance_modes_and_parity_integration(tmp_path: Path):
    pipe = build_pipeline()
    scene = pipe.ingest(TEST_FIX / "two_shot_dialogue.yaml")

    # Default inferred
    scene.lighting.provenance = "inferred"
    scene.lighting.environment_ref = None
    prov_inf = resolve_lighting_provenance(scene)
    assert isinstance(prov_inf.ibl, IBLSpec)
    assert prov_inf.mode == "inferred"
    assert 0.4 <= prov_inf.confidence <= 0.7
    ent_inf = lighting_parity_entry(scene)
    assert ent_inf["capability"] == "lighting_ibl"
    assert ent_inf["status"] == "approximated"
    assert ent_inf["provenance"] == "estimated"

    # Dynamic
    scene.lighting.provenance = "dynamic"
    prov_dyn = resolve_lighting_provenance(scene)
    assert prov_dyn.mode == "dynamic"
    assert prov_dyn.confidence >= 0.85
    ent_dyn = lighting_parity_entry(scene)
    assert ent_dyn["status"] == "exact"
    assert ent_dyn["provenance"] == "computed"

    # Baked
    scene.lighting.provenance = "baked"
    scene.lighting.environment_ref = "studio_noon.exr"
    prov_baked = resolve_lighting_provenance(scene)
    assert prov_baked.mode == "baked"
    assert prov_baked.source == "studio_noon.exr"
    assert prov_baked.confidence >= 0.9
    ent_baked = lighting_parity_entry(scene)
    assert ent_baked["status"] == "exact"
    assert ent_baked["provenance"] == "measured"

    # Exported bundle parity_report.json includes lighting_ibl
    report = pipe.gate(scene)
    bundle = pipe.export(scene, report, tmp_path)
    parity = json.loads((bundle / "parity_report.json").read_text(encoding="utf-8"))
    by_cap = {e["capability"]: e for e in parity["entries"]}
    assert "lighting_ibl" in by_cap
    assert by_cap["lighting_ibl"]["status"] == "exact"
    assert by_cap["lighting_ibl"]["provenance"] == "measured"

    # Invalid mode rejected
    scene.lighting.provenance = "bogus"
    with pytest.raises(Scene2RenderError):
        resolve_lighting_provenance(scene)


# ---------------------------------------------------------------------------
# 3. trust.py: key rotation, revocation, redaction, CLI, and optional Ed25519
# ---------------------------------------------------------------------------


def test_keyring_rotation_and_revocation(tmp_path: Path):
    pipe = build_pipeline()
    scene = pipe.ingest(TEST_FIX / "two_shot_dialogue.yaml")
    report = pipe.gate(scene)

    ring = KeyRing()
    ring.add_hmac("studio-k1", b"secret-one-material", make_active=True)
    ring.add_hmac("studio-k2", b"secret-two-material")

    b1 = pipe.export(scene, report, tmp_path / "b1", keyring=ring)
    ring.rotate("studio-k2")
    b2 = pipe.export(scene, report, tmp_path / "b2", keyring=ring)

    # Both rotated bundles verify against the same keyring
    r1 = verify_bundle(b1, keyring=ring)
    r2 = verify_bundle(b2, keyring=ring)
    assert r1["ok"] and r1["key_id"] == "studio-k1"
    assert r2["ok"] and r2["key_id"] == "studio-k2"

    # Revoking k1 rejects b1 while b2 still passes
    ring.revoke("studio-k1")
    r1_rev = verify_bundle(b1, keyring=ring)
    assert not r1_rev["ok"]
    assert any("revoked" in err for err in r1_rev["errors"])
    assert verify_bundle(b2, keyring=ring)["ok"]

    # Direct revoked_key_ids also rejects
    r2_rev = verify_bundle(b2, keyring=ring, revoked_key_ids={"studio-k2"})
    assert not r2_rev["ok"]
    assert any("revoked" in err for err in r2_rev["errors"])

    # Unknown key_id rejected
    other_ring = KeyRing().add_hmac("studio-k3", b"secret-three")
    r_unk = verify_bundle(b2, keyring=other_ring)
    assert not r_unk["ok"]
    assert any("unknown key_id" in err for err in r_unk["errors"])


def test_redact_bundle_round_trip_and_cli(tmp_path: Path, monkeypatch, capsys):
    pipe = build_pipeline()
    scene = pipe.ingest(REPO_FIX / "mom_and_child.yaml")
    report = pipe.gate(scene)
    bundle = pipe.export(
        scene,
        report,
        tmp_path / "orig",
        attribution="Studio Author",
        usage_terms="Internal review only",
    )
    assert (bundle / "editorial" / "dialogue.srt").is_file()

    redacted = redact_bundle(
        bundle,
        tmp_path / "redacted_api",
        fields=["license.attribution", "license.usage_terms"],
        drop_dialogue=True,
    )
    res = verify_bundle(redacted)
    assert res["ok"], res
    assert res["redacted"] is True
    assert not (redacted / "editorial" / "dialogue.srt").exists()

    manifest = json.loads((redacted / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["license"]["attribution"] == "[REDACTED]"
    assert manifest["license"]["usage_terms"] == "[REDACTED]"
    assert manifest["redaction"]["drop_dialogue"] is True
    assert "editorial/dialogue.srt" in manifest["redaction"]["dropped_paths"]

    ir_doc = json.loads((redacted / "ir.scene.json").read_text(encoding="utf-8"))
    assert ir_doc.get("dialogue", []) == []
    assert all(s.get("dialogue", []) == [] for s in ir_doc.get("shots", []))

    # CLI redact + telemetry + verify --revoked-key-id
    tel_file = tmp_path / "telemetry.ndjson"
    monkeypatch.setenv("AED_TELEMETRY_PATH", str(tel_file))
    rc = cli_main([
        "redact",
        "--bundle",
        str(bundle),
        "--out",
        str(tmp_path / "redacted_cli"),
        "--drop-dialogue",
        "--field",
        "license.attribution",
        "--json",
    ])
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["ok"] is True
    assert verify_bundle(tmp_path / "redacted_cli")["ok"]
    assert tel_file.is_file()
    tel_row = json.loads(tel_file.read_text(encoding="utf-8").splitlines()[0])
    assert tel_row["tool"] == "scene2render" and tel_row["exit_code"] == 0

    rc_rev = cli_main(["verify", str(tmp_path / "redacted_cli"), "--revoked-key-id", "dev-integrity", "--json"])
    assert rc_rev == 1
    rev_json = json.loads(capsys.readouterr().out)
    assert rev_json["ok"] is False
    assert any("revoked" in e for e in rev_json["errors"])


def test_ed25519_signing_and_missing_extra_error(tmp_path: Path, monkeypatch):
    if has_ed25519_support():
        priv_pem, pub_pem = generate_ed25519_keypair()
        sign_ring = KeyRing().add_ed25519("ed-k1", private_key=priv_pem, public_key=pub_pem, make_active=True)
        pub_ring = KeyRing().add_ed25519("ed-k1", public_key=pub_pem)

        pipe = build_pipeline()
        scene = pipe.ingest(TEST_FIX / "two_shot_dialogue.yaml")
        report = pipe.gate(scene)
        bundle = pipe.export(scene, report, tmp_path / "ed_bundle", keyring=sign_ring)

        ok = verify_bundle(bundle, keyring=pub_ring)
        assert ok["ok"], ok
        assert ok["algorithm"] == ED25519_ALG
        assert ok["key_id"] == "ed-k1"

        # Tampering fails Ed25519 verification
        ir_path = bundle / "ir.scene.json"
        ir_path.write_text(ir_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        bad = verify_bundle(bundle, keyring=pub_ring)
        assert not bad["ok"]

    # Always verify clean Scene2RenderError when cryptography is unavailable
    real_import = builtins.__import__

    def _block_crypto(name, *args, **kwargs):
        if name == "cryptography" or name.startswith("cryptography."):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_crypto)
    with pytest.raises(Scene2RenderError, match=r"scene2render\[trust\]"):
        generate_ed25519_keypair()


# ---------------------------------------------------------------------------
# 4. runtime/neural_audit.py
# ---------------------------------------------------------------------------


def test_select_execution_providers_priority():
    assert select_execution_providers(["CPUExecutionProvider", "DmlExecutionProvider", "CUDAExecutionProvider"]) == [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert select_execution_providers(["CPUExecutionProvider", "DmlExecutionProvider"]) == [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert select_execution_providers(["CPUExecutionProvider"]) == ["CPUExecutionProvider"]
    assert select_execution_providers([]) == ["CPUExecutionProvider"]


class _MockSession:
    def __init__(self, scores: tuple[float, float], providers: list[str]) -> None:
        self._scores = scores
        self._providers = providers
        self.calls: list[tuple[int, ...]] = []

    def get_inputs(self):
        return [SimpleNamespace(name="rgb")]

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def run(self, output_names, feed_dict):
        tensor = feed_dict["rgb"]
        self.calls.append(tuple(tensor.shape))
        pose, depth = self._scores
        return [np.array([pose], dtype=np.float32), np.array([depth], dtype=np.float32)]


class _MockBackend:
    def __init__(self, available: list[str], scores: tuple[float, float]) -> None:
        self._available = available
        self._scores = scores
        self.requested_providers: list[str] = []

    def available_providers(self) -> list[str]:
        return list(self._available)

    def create_session(self, model_path, providers: list[str]):
        self.requested_providers = list(providers)
        return _MockSession(self._scores, providers)


def test_neural_frame_auditor_pass_fail_and_fallback(tmp_path: Path, monkeypatch):
    assert issubclass(NeuralFrameAuditor, FrameAuditor)
    assert issubclass(NeuralFrameAuditor, PostAuditor)

    pipe = build_pipeline()
    scene = pipe.ingest(TEST_FIX / "two_shot_dialogue.yaml")
    report = pipe.gate(scene)
    bundle = pipe.export(scene, report, tmp_path / "b")
    frames = bundle / "payload"

    # 1. Deterministic fallback when no model/session is supplied
    det_only = NeuralFrameAuditor().audit_frames(bundle, frames)
    assert det_only.passed is True
    assert det_only.summary["neural"]["enabled"] is False

    # 2. Clean pass with mock ONNX session + CUDA->CPU selection
    ok_backend = _MockBackend(["CPUExecutionProvider", "CUDAExecutionProvider"], (0.04, 0.05))
    ok_report = NeuralFrameAuditor(model_path=tmp_path / "fake.onnx", backend=ok_backend).audit_frames(bundle, frames)
    assert ok_report.passed is True
    assert ok_backend.requested_providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert ok_report.summary["neural"]["enabled"] is True
    assert ok_report.summary["neural"]["shots_checked"] == len(scene.shots)

    # 3. Photoreal pose + depth drift caught
    bad_backend = _MockBackend(["CPUExecutionProvider"], (0.32, 0.28))
    bad_report = NeuralFrameAuditor(model_path=tmp_path / "fake.onnx", backend=bad_backend).audit_frames(bundle, frames)
    assert bad_report.passed is False
    codes = {f.code for f in bad_report.findings}
    assert "neural_pose_mismatch" in codes
    assert "neural_depth_drift" in codes

    # 4. Graceful error when onnxruntime is missing
    real_import = builtins.__import__

    def _block_ort(name, *args, **kwargs):
        if name == "onnxruntime" or name.startswith("onnxruntime."):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_ort)
    with pytest.raises(Scene2RenderError, match=r"scene2render\[audit-gpu\]"):
        OnnxRuntimeBackend().available_providers()


@pytest.mark.parametrize("case", ["parent", "inside", "existing"])
def test_redact_bundle_refuses_overlapping_or_existing_output(tmp_path: Path, case: str):
    src = tmp_path / "source.bundle"
    src.mkdir()
    (src / "manifest.json").write_text('{"files": []}', encoding="utf-8")
    (src / "payload.txt").write_text("synthetic payload", encoding="utf-8")
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "keep.txt").write_text("keep", encoding="utf-8")
    dst = {"parent": tmp_path, "inside": src / "nested", "existing": existing}[case]

    with pytest.raises(Scene2RenderError):
        redact_bundle(src, dst)

    assert (src / "manifest.json").read_text(encoding="utf-8") == '{"files": []}'
    assert (src / "payload.txt").read_text(encoding="utf-8") == "synthetic payload"
    assert (existing / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert not (src / "nested").exists()


@pytest.mark.parametrize("case", ["source_file", "source_root", "output_root", "hardlink"])
def test_redact_bundle_refuses_links(tmp_path: Path, case: str, monkeypatch):
    import os
    import stat

    src = tmp_path / "source.bundle"
    src.mkdir()
    (src / "manifest.json").write_text('{"files": []}', encoding="utf-8")
    external = tmp_path / "external"
    external.mkdir()
    content = external / "external.txt"
    content.write_text("synthetic external content", encoding="utf-8")
    dst = tmp_path / "redacted"
    linked = None
    if case == "source_file":
        linked = src / "linked.txt"
        linked.write_text("synthetic linked content", encoding="utf-8")
    elif case == "source_root":
        linked = src
    elif case == "output_root":
        dst.mkdir()
        linked = dst
    else:
        os.link(content, src / "linked.txt")

    original_lstat = Path.lstat

    def simulated_lstat(path: Path):
        info = original_lstat(path)
        if path == linked:
            return SimpleNamespace(
                st_mode=stat.S_IFLNK | 0o777,
                st_nlink=info.st_nlink,
                st_file_attributes=0,
            )
        return info

    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", simulated_lstat)
        with pytest.raises(Scene2RenderError, match="unsafe output path"):
            redact_bundle(src, dst)

    assert content.read_text(encoding="utf-8") == "synthetic external content"
    assert (src / "manifest.json").read_text(encoding="utf-8") == '{"files": []}'
    if case != "output_root":
        assert not dst.exists()
    else:
        assert list(dst.iterdir()) == []


def test_world_cache_refuses_linked_output(tmp_path: Path):
    import os

    cache_dir = tmp_path / "cache"
    cache = WorldCacheStore(cache_dir)
    external = tmp_path / "external.txt"
    external.write_text("keep", encoding="utf-8")
    os.link(external, cache_dir / "sample.meta.json")

    with pytest.raises(Scene2RenderError, match="unsafe output path"):
        cache.put("sample", np.zeros((2, 2, 3), dtype=np.uint8), np.ones((2, 2), dtype=np.uint8))

    assert external.read_text(encoding="utf-8") == "keep"
    assert not (cache_dir / "sample.rgb.png").exists()

"""Bundle trust: keyring rotation, revocation, deterministic redaction, and optional Ed25519."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from scene2render.errors import Scene2RenderError
from scene2render.ir.identifiers import check_output_tree

HMAC_ALG = "hmac-sha256"
ED25519_ALG = "ed25519"
DEV_KEY_ID = "dev-integrity"
DEV_KEY = b"scene2render-dev-integrity-key"


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_bundle_rel(bundle: Path, rel: str) -> Path:
    if not rel or rel.startswith("/") or "\\" in rel or ".." in Path(rel).parts:
        raise Scene2RenderError(f"unsafe bundle path: {rel}")
    target = (bundle / rel).resolve()
    if bundle.resolve() not in target.parents and target != bundle.resolve():
        raise Scene2RenderError(f"unsafe bundle path: {rel}")
    return target


def load_hmac_key(path: str | None) -> tuple[bytes, str] | None:
    key_path = path or os.environ.get("SCENE2RENDER_SIGNING_KEY")
    if not key_path:
        return None
    p = Path(key_path)
    if not p.is_file():
        raise Scene2RenderError("signing key file not found")
    data = p.read_bytes().strip()
    if not data:
        raise Scene2RenderError("signing key file is empty")
    return data, p.stem


def _import_ed25519():
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )
    except ImportError as exc:
        raise Scene2RenderError(
            "Ed25519 signing requires the optional trust extra: pip install 'scene2render[trust]'"
        ) from exc
    return Ed25519PrivateKey, Ed25519PublicKey, serialization, InvalidSignature


def has_ed25519_support() -> bool:
    try:
        _import_ed25519()
        return True
    except Scene2RenderError:
        return False


def generate_ed25519_keypair() -> tuple[bytes, bytes]:
    """Generate a PEM-encoded (private_pem, public_pem) Ed25519 keypair."""
    Ed25519PrivateKey, _, serialization, _ = _import_ed25519()
    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return priv_pem, pub_pem


@dataclass(frozen=True)
class KeyRecord:
    key_id: str
    algorithm: str = HMAC_ALG
    secret: bytes | None = None
    private_key: bytes | None = None
    public_key: bytes | None = None


@dataclass
class KeyRing:
    """Named signing and verification keys with active-key rotation and revocation."""

    keys: dict[str, KeyRecord] = field(default_factory=dict)
    signing_key_id: str | None = None
    revoked_key_ids: set[str] = field(default_factory=set)

    def add_hmac(self, key_id: str, secret: bytes, *, make_active: bool = False) -> KeyRing:
        if not key_id or not secret:
            raise Scene2RenderError("HMAC key_id and secret must be non-empty")
        self.keys[key_id] = KeyRecord(key_id=key_id, algorithm=HMAC_ALG, secret=bytes(secret))
        if make_active or self.signing_key_id is None:
            self.signing_key_id = key_id
        return self

    def add_ed25519(
        self,
        key_id: str,
        *,
        private_key: bytes | None = None,
        public_key: bytes | None = None,
        make_active: bool = False,
    ) -> KeyRing:
        if not key_id:
            raise Scene2RenderError("Ed25519 key_id must be non-empty")
        if private_key is None and public_key is None:
            raise Scene2RenderError("Ed25519 key requires private_key and/or public_key")
        self.keys[key_id] = KeyRecord(
            key_id=key_id,
            algorithm=ED25519_ALG,
            private_key=bytes(private_key) if private_key is not None else None,
            public_key=bytes(public_key) if public_key is not None else None,
        )
        if make_active or (self.signing_key_id is None and private_key is not None):
            self.signing_key_id = key_id
        return self

    def rotate(self, key_id: str) -> None:
        if key_id not in self.keys:
            raise Scene2RenderError(f"cannot rotate to unknown key_id: {key_id}")
        if key_id in self.revoked_key_ids:
            raise Scene2RenderError(f"cannot rotate to revoked key_id: {key_id}")
        self.signing_key_id = key_id

    def revoke(self, key_id: str) -> None:
        self.revoked_key_ids.add(key_id)

    def is_revoked(self, key_id: str) -> bool:
        return key_id in self.revoked_key_ids

    def get(self, key_id: str) -> KeyRecord | None:
        return self.keys.get(key_id)

    def active_key(self) -> KeyRecord | None:
        if self.signing_key_id is None:
            return None
        record = self.keys.get(self.signing_key_id)
        if record is None:
            raise Scene2RenderError(f"active signing_key_id not found: {self.signing_key_id}")
        if self.signing_key_id in self.revoked_key_ids:
            raise Scene2RenderError(f"active signing_key_id is revoked: {self.signing_key_id}")
        return record


def _load_ed25519_private(raw: bytes):
    Ed25519PrivateKey, _, serialization, _ = _import_ed25519()
    if raw.startswith(b"-----BEGIN"):
        key = serialization.load_pem_private_key(raw, password=None)
        if not isinstance(key, Ed25519PrivateKey):
            raise Scene2RenderError("provided PEM key is not an Ed25519 private key")
        return key
    return Ed25519PrivateKey.from_private_bytes(raw)


def _load_ed25519_public(raw: bytes):
    _, Ed25519PublicKey, serialization, _ = _import_ed25519()
    if raw.startswith(b"-----BEGIN"):
        key = serialization.load_pem_public_key(raw)
        if not isinstance(key, Ed25519PublicKey):
            raise Scene2RenderError("provided PEM key is not an Ed25519 public key")
        return key
    return Ed25519PublicKey.from_public_bytes(raw)


def sign_manifest_with_record(manifest: dict[str, Any], record: KeyRecord) -> dict[str, str]:
    body = {k: v for k, v in manifest.items() if k != "signatures"}
    payload = canonical_json(body)
    if record.algorithm == HMAC_ALG:
        if not record.secret:
            raise Scene2RenderError(f"HMAC key {record.key_id!r} has no secret bytes")
        sig = hmac.new(record.secret, payload, hashlib.sha256).hexdigest()
        return {"alg": HMAC_ALG, "key_id": record.key_id, "value": sig}
    if record.algorithm == ED25519_ALG:
        if not record.private_key:
            raise Scene2RenderError(f"Ed25519 key {record.key_id!r} has no private key for signing")
        priv = _load_ed25519_private(record.private_key)
        sig = priv.sign(payload).hex()
        return {"alg": ED25519_ALG, "key_id": record.key_id, "value": sig}
    raise Scene2RenderError(f"unsupported signature algorithm: {record.algorithm}")


def verify_manifest_with_record(manifest: dict[str, Any], sig_value: str, record: KeyRecord) -> bool:
    body = {k: v for k, v in manifest.items() if k != "signatures"}
    payload = canonical_json(body)
    if record.algorithm == HMAC_ALG:
        if not record.secret:
            return False
        expected = hmac.new(record.secret, payload, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, sig_value)
    if record.algorithm == ED25519_ALG:
        _, _, _, InvalidSignature = _import_ed25519()
        if record.public_key is not None:
            pub = _load_ed25519_public(record.public_key)
        elif record.private_key is not None:
            pub = _load_ed25519_private(record.private_key).public_key()
        else:
            return False
        try:
            pub.verify(bytes.fromhex(sig_value), payload)
            return True
        except (InvalidSignature, ValueError):
            return False
    raise Scene2RenderError(f"unsupported signature algorithm: {record.algorithm}")


def verify_bundle_trust(
    bundle: Path,
    signing_key: str | None = None,
    *,
    keyring: KeyRing | None = None,
    revoked_key_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    bundle = Path(bundle)
    manifest_path = bundle / "manifest.json"
    if not manifest_path.is_file():
        raise Scene2RenderError("manifest.json is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    sigs = manifest.get("signatures") or []
    revoked = set(revoked_key_ids or ())
    if keyring is not None:
        revoked.update(keyring.revoked_key_ids)

    key_id: str | None = None
    alg: str | None = None
    if not sigs:
        errors.append("bundle is unsigned")
    else:
        sig = sigs[0]
        alg = sig.get("alg")
        key_id = sig.get("key_id")
        if alg not in (HMAC_ALG, ED25519_ALG):
            errors.append("unsupported signature algorithm")
        elif key_id in revoked:
            errors.append(f"key_id '{key_id}' is revoked")
        else:
            record: KeyRecord | None = None
            if keyring is not None and key_id is not None:
                record = keyring.get(key_id)
                if record is None:
                    errors.append(f"unknown key_id '{key_id}'")
            else:
                key_info = load_hmac_key(signing_key)
                if alg == HMAC_ALG:
                    if key_id == DEV_KEY_ID and key_info is None:
                        record = KeyRecord(key_id=DEV_KEY_ID, algorithm=HMAC_ALG, secret=DEV_KEY)
                    elif key_info is None:
                        errors.append("signing key required for this key_id")
                    else:
                        record = KeyRecord(key_id=str(key_id or key_info[1]), algorithm=HMAC_ALG, secret=key_info[0])
                elif alg == ED25519_ALG:
                    if key_info is None:
                        errors.append("public key required for ed25519 verification")
                    else:
                        record = KeyRecord(key_id=str(key_id or key_info[1]), algorithm=ED25519_ALG, public_key=key_info[0])

            if record is not None:
                if record.algorithm != alg:
                    errors.append(f"key_id '{key_id}' algorithm mismatch ({record.algorithm} != {alg})")
                elif not verify_manifest_with_record(manifest, str(sig.get("value", "")), record):
                    errors.append("signature mismatch")

    for item in manifest.get("files") or []:
        rel = str(item.get("path", ""))
        try:
            path = safe_bundle_rel(bundle, rel)
        except Scene2RenderError as exc:
            errors.append(str(exc))
            continue
        if not path.is_file():
            errors.append(f"missing file {rel}")
            continue
        if sha256_file(path) != item.get("sha256"):
            errors.append(f"digest mismatch {rel}")
        if path.stat().st_size != item.get("size_bytes"):
            errors.append(f"size mismatch {rel}")

    return {
        "ok": not errors,
        "bundle": bundle.name,
        "scene_id": manifest.get("scene_id"),
        "key_id": key_id,
        "algorithm": alg,
        "license": manifest.get("license"),
        "quarantined": manifest.get("quarantined"),
        "redacted": bool(manifest.get("redaction")),
        "errors": errors,
    }


def _redact_dotted_field(doc: dict[str, Any], dotted: str) -> bool:
    parts = [p for p in dotted.split(".") if p]
    if not parts:
        return False
    cur: Any = doc
    for part in parts[:-1]:
        if not isinstance(cur, dict) or part not in cur:
            return False
        cur = cur[part]
    leaf = parts[-1]
    if not isinstance(cur, dict) or leaf not in cur:
        return False
    val = cur[leaf]
    if isinstance(val, list):
        cur[leaf] = []
    elif isinstance(val, dict):
        cur[leaf] = {}
    else:
        cur[leaf] = "[REDACTED]"
    return True


def redact_bundle(
    bundle_dir: Path,
    out_dir: Path,
    *,
    fields: list[str] | None = None,
    drop_paths: list[str] | None = None,
    drop_dialogue: bool = False,
    signing_key: str | None = None,
    keyring: KeyRing | None = None,
) -> Path:
    """Create a new signed bundle with selected fields/paths redacted and digests recomputed."""
    check_output_tree(Path(bundle_dir))
    check_output_tree(Path(out_dir))
    src = Path(bundle_dir).resolve()
    dst = Path(out_dir).resolve()
    manifest_path = src / "manifest.json"
    if not manifest_path.is_file():
        raise Scene2RenderError("manifest.json is missing")
    if src == dst or src in dst.parents or dst in src.parents:
        raise Scene2RenderError("redacted output directory must not overlap the source bundle")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if dst.exists() and any(dst.iterdir()):
        raise Scene2RenderError("redacted output directory must be new or empty")
    dst.mkdir(parents=True, exist_ok=True)

    drop_set = {p.strip().lstrip("/") for p in (drop_paths or []) if p.strip()}
    dropped_rels: list[str] = []

    for path in sorted(p for p in src.rglob("*") if p.is_file() and p.name != "manifest.json"):
        rel = path.relative_to(src).as_posix()
        if rel in drop_set or (drop_dialogue and (rel.endswith(".srt") or rel == "editorial/dialogue.srt")):
            dropped_rels.append(rel)
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)

    requested_fields = list(fields or [])
    if drop_dialogue and "dialogue" not in requested_fields:
        requested_fields.append("dialogue")

    redacted_fields: set[str] = set()
    ir_path = dst / "ir.scene.json"
    if ir_path.is_file():
        ir_doc = json.loads(ir_path.read_text(encoding="utf-8"))
        changed_ir = False
        if drop_dialogue:
            if "dialogue" in ir_doc:
                ir_doc["dialogue"] = []
                changed_ir = True
                redacted_fields.add("dialogue")
            for shot in ir_doc.get("shots") or []:
                if isinstance(shot, dict) and "dialogue" in shot:
                    shot["dialogue"] = []
                    changed_ir = True
                    redacted_fields.add("shots.dialogue")
        for fld in requested_fields:
            if _redact_dotted_field(ir_doc, fld):
                changed_ir = True
                redacted_fields.add(fld)
        if changed_ir:
            ir_path.write_text(json.dumps(ir_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    for fld in requested_fields:
        if _redact_dotted_field(manifest, fld):
            redacted_fields.add(fld)

    new_files = []
    for path in sorted(p for p in dst.rglob("*") if p.is_file() and p.name != "manifest.json"):
        rel = path.relative_to(dst).as_posix()
        new_files.append({"path": rel, "sha256": sha256_file(path), "size_bytes": path.stat().st_size})

    manifest["files"] = new_files
    manifest["redaction"] = {
        "source_bundle": src.name,
        "fields": sorted(redacted_fields),
        "dropped_paths": sorted(dropped_rels),
        "drop_dialogue": bool(drop_dialogue),
    }

    if keyring is not None:
        record = keyring.active_key()
        if record is None:
            raise Scene2RenderError("keyring has no active signing key")
    else:
        key_info = load_hmac_key(signing_key)
        if key_info is None:
            record = KeyRecord(key_id=DEV_KEY_ID, algorithm=HMAC_ALG, secret=DEV_KEY)
        else:
            record = KeyRecord(key_id=key_info[1], algorithm=HMAC_ALG, secret=key_info[0])

    manifest["signatures"] = [sign_manifest_with_record(manifest, record)]
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dst

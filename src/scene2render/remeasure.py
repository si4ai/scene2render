"""Zero-token A/B remeasure of exported bundles: previous release vs candidate.

Pure Python, numpy, and Pillow. No network and no model calls. Compares gate
verdicts, deterministic PNG passes, parity downgrades, stat_block timing, and
offline verification, and writes a labeled side-by-side PNG only where pixels
actually differ.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scene2render.errors import Scene2RenderError
from scene2render.exporters.bundle import verify_bundle

PASS_KINDS = ("id", "depth", "normal", "overlay", "contact_sheet")
PARITY_RANK = {"exact": 0, "approximated": 1, "dropped": 2}
SCENE_SUFFIXES = (".yaml", ".yml", ".json")
LABEL_H = 16
GAP = 4


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Scene2RenderError(f"cannot read {path.name} in {path.parent.name}: {exc.__class__.__name__}") from exc


def _is_bundle(path: Path) -> bool:
    return path.is_dir() and (path / "manifest.json").is_file()


def _pass_kind(name: str) -> str | None:
    if name == "contact_sheet.png":
        return "contact_sheet"
    if not name.endswith(".png") or "." not in name[:-4]:
        return None
    kind = name[:-4].rsplit(".", 1)[1]
    return kind if kind in PASS_KINDS else None


@dataclass
class Snapshot:
    """One side of a comparison: a name and the bundle directories under it."""

    label: str
    bundles: dict[str, Path]
    temp: tempfile.TemporaryDirectory | None = None

    def close(self) -> None:
        if self.temp is not None:
            self.temp.cleanup()
            self.temp = None


class SnapshotSource(ABC):
    """Turns a path (bundle, directory of bundles, or scene fixtures) into a snapshot."""

    @abstractmethod
    def accepts(self, path: Path) -> bool: ...

    @abstractmethod
    def load(self, path: Path, label: str) -> Snapshot: ...


class BundleSource(SnapshotSource):
    def accepts(self, path: Path) -> bool:
        if _is_bundle(path):
            return True
        return path.is_dir() and any(_is_bundle(p) for p in path.iterdir())

    def load(self, path: Path, label: str) -> Snapshot:
        if _is_bundle(path):
            found = [path]
        else:
            found = sorted(p for p in path.iterdir() if _is_bundle(p))
        bundles: dict[str, Path] = {}
        for bundle in found:
            scene_id = str(_read_json(bundle / "manifest.json").get("scene_id") or bundle.name)
            bundles[scene_id] = bundle
        return Snapshot(label, bundles)


class SceneFixtureSource(SnapshotSource):
    """A directory of YAML/JSON blocking files, exported by this installed version."""

    def accepts(self, path: Path) -> bool:
        if path.is_file():
            return path.suffix.lower() in SCENE_SUFFIXES
        return path.is_dir() and any(p.is_file() and p.suffix.lower() in SCENE_SUFFIXES for p in path.iterdir())

    def load(self, path: Path, label: str) -> Snapshot:
        from scene2render.factory import build_pipeline

        scenes = [path] if path.is_file() else sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() in SCENE_SUFFIXES
        )
        temp = tempfile.TemporaryDirectory(prefix="scene2render-remeasure-")
        out = Path(temp.name)
        pipe = build_pipeline("cpu")
        bundles: dict[str, Path] = {}
        for scene_path in scenes:
            scene = pipe.ingest(scene_path)
            report = pipe.gate(scene)
            bundle = pipe.export(scene, report, out)
            bundles[scene.scene_id] = bundle
        return Snapshot(label, bundles, temp)


SOURCES: tuple[SnapshotSource, ...] = (BundleSource(), SceneFixtureSource())


def load_snapshot(path: Path, label: str) -> Snapshot:
    path = Path(path)
    if not path.exists():
        raise Scene2RenderError(f"{label} path not found: {path.name}")
    for source in SOURCES:
        if source.accepts(path):
            return source.load(path, label)
    raise Scene2RenderError(f"{label} path holds no bundles or scene fixtures: {path.name}")


@dataclass
class GateDiff:
    baseline: str
    candidate: str
    errors: list[int]
    warnings: list[int]
    codes_added: list[str] = field(default_factory=list)
    codes_removed: list[str] = field(default_factory=list)
    change: str = "unchanged"


@dataclass
class PngDiff:
    file: str
    kind: str
    baseline_sha256: str | None
    candidate_sha256: str | None
    hash_equal: bool
    pixels_equal: bool
    mae: float | None
    max_abs_diff: int | None
    size_changed: bool = False
    side_by_side: str | None = None


@dataclass
class ParityDiff:
    baseline: dict[str, int]
    candidate: dict[str, int]
    delta: dict[str, int]
    capability_changes: list[dict] = field(default_factory=list)
    change: str = "unchanged"


@dataclass
class TimingDiff:
    raster_ms: list[float]
    export_ms: list[float]
    raster_ms_delta: float
    export_ms_delta: float


@dataclass
class VerifyDiff:
    baseline_ok: bool
    candidate_ok: bool
    baseline_errors: list[str] = field(default_factory=list)
    candidate_errors: list[str] = field(default_factory=list)


@dataclass
class FixtureDiff:
    fixture: str
    presence: str  # both | baseline_only | candidate_only
    gate: GateDiff | None = None
    pngs: list[PngDiff] = field(default_factory=list)
    parity: ParityDiff | None = None
    timing: TimingDiff | None = None
    verify: VerifyDiff | None = None
    manifest_bytes: list[int] = field(default_factory=list)
    parity_report_bytes: list[int] = field(default_factory=list)
    regressions: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)

    @property
    def png_changed(self) -> int:
        return sum(1 for p in self.pngs if not p.pixels_equal)

    @property
    def side_by_side(self) -> list[str]:
        return [p.side_by_side for p in self.pngs if p.side_by_side]


@dataclass
class RemeasureResult:
    fixtures: list[FixtureDiff]
    out_dir: str | None = None

    @property
    def regressions(self) -> list[str]:
        return [f"{f.fixture}: {r}" for f in self.fixtures for r in f.regressions]

    @property
    def ok(self) -> bool:
        return not self.regressions

    def to_dict(self) -> dict:
        fixtures = []
        for f in self.fixtures:
            d = asdict(f)
            d["png_changed"] = f.png_changed
            d["side_by_side"] = f.side_by_side
            fixtures.append(d)
        return {
            "ok": self.ok,
            "regressions": self.regressions,
            "side_by_side": [s for f in self.fixtures for s in f.side_by_side],
            "out_dir": self.out_dir,
            "fixtures": fixtures,
        }


def _gate_state(bundle: Path) -> tuple[str, int, int, set[str]]:
    manifest = _read_json(bundle / "manifest.json")
    stat = manifest.get("stat_block") or {}
    verdict = "quarantined" if manifest.get("quarantined") else "ready"
    codes: set[str] = set()
    log = bundle / "telemetry" / "gate_log.ndjson"
    if log.is_file():
        for line in log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            code = rec.get("code")
            if code and code != "pass":
                codes.add(f"{rec.get('severity', 'error')}:{rec.get('gate', '')}:{code}")
    return verdict, int(stat.get("gate_errors", 0)), int(stat.get("gate_warnings", 0)), codes


def _compare_gate(base: Path, cand: Path, diff: FixtureDiff) -> None:
    bv, be, bw, bc = _gate_state(base)
    cv, ce, cw, cc = _gate_state(cand)
    g = GateDiff(bv, cv, [be, ce], [bw, cw], sorted(cc - bc), sorted(bc - cc))
    worse = (bv == "ready" and cv == "quarantined") or ce > be or cw > bw or any(
        c.startswith("error:") for c in g.codes_added
    )
    better = (bv == "quarantined" and cv == "ready") or ce < be or cw < bw or any(
        c.startswith("error:") for c in g.codes_removed
    )
    if worse:
        g.change = "regressed"
        diff.regressions.append(f"gate {bv} -> {cv}, errors {be} -> {ce}, warnings {bw} -> {cw}")
    elif better:
        g.change = "improved"
        diff.improvements.append(f"gate {bv} -> {cv}, errors {be} -> {ce}, warnings {bw} -> {cw}")
    diff.gate = g


def _pixels(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"), dtype=np.int16)


def _side_by_side(base: Path | None, cand: Path | None, dest: Path) -> None:
    blank = Image.new("RGBA", (64, 36), (40, 40, 40, 255))

    def open_or_blank(p: Path | None) -> Image.Image:
        if p is None or not p.is_file():
            return blank.copy()
        with Image.open(p) as im:
            return im.convert("RGBA")

    left, right = open_or_blank(base), open_or_blank(cand)
    h = max(left.height, right.height)
    canvas = Image.new("RGBA", (left.width + right.width + GAP, h + LABEL_H), (8, 8, 10, 255))
    canvas.paste(left, (0, LABEL_H))
    canvas.paste(right, (left.width + GAP, LABEL_H))
    draw = ImageDraw.Draw(canvas)
    draw.text((3, 2), "baseline", fill=(230, 230, 230, 255))
    draw.text((left.width + GAP + 3, 2), "candidate", fill=(230, 230, 230, 255))
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, format="PNG")


def _compare_pngs(base: Path, cand: Path, fixture: str, out_dir: Path | None, diff: FixtureDiff) -> None:
    def listing(bundle: Path) -> dict[str, Path]:
        payload = bundle / "payload"
        if not payload.is_dir():
            return {}
        return {p.name: p for p in sorted(payload.glob("*.png")) if _pass_kind(p.name)}

    b_files, c_files = listing(base), listing(cand)
    for name in sorted(set(b_files) | set(c_files)):
        bp, cp = b_files.get(name), c_files.get(name)
        b_hash = _sha256(bp) if bp else None
        c_hash = _sha256(cp) if cp else None
        kind = _pass_kind(name) or ""
        size_changed = False
        if bp and cp:
            a, b = _pixels(bp), _pixels(cp)
            if a.shape != b.shape:
                size_changed = True
                pixels_equal, mae, max_abs = False, None, None
            else:
                delta = np.abs(a - b)
                pixels_equal = not bool(delta.any())
                mae = round(float(delta.mean()), 6)
                max_abs = int(delta.max()) if delta.size else 0
        else:
            pixels_equal, mae, max_abs = False, None, None
        png = PngDiff(name, kind, b_hash, c_hash, b_hash == c_hash and b_hash is not None, pixels_equal, mae, max_abs, size_changed)
        if not pixels_equal and out_dir is not None:
            stem = name[:-4]
            dest = out_dir / f"{fixture}_{stem}_ab.png"
            _side_by_side(bp, cp, dest)
            png.side_by_side = dest.name
        diff.pngs.append(png)


def _parity_counts(report: dict) -> dict[str, int]:
    summary = report.get("summary") or {}
    return {s: int(summary.get(s, 0)) for s in PARITY_RANK}


def _compare_parity(base: Path, cand: Path, diff: FixtureDiff) -> None:
    def load(bundle: Path) -> dict:
        path = bundle / "parity_report.json"
        return _read_json(path) if path.is_file() else {}

    b_rep, c_rep = load(base), load(cand)
    bc, cc = _parity_counts(b_rep), _parity_counts(c_rep)
    b_caps = {e.get("capability"): e.get("status") for e in b_rep.get("entries") or []}
    c_caps = {e.get("capability"): e.get("status") for e in c_rep.get("entries") or []}
    changes: list[dict] = []
    worse = cc["dropped"] > bc["dropped"]
    better = cc["dropped"] < bc["dropped"]
    for cap in sorted(set(b_caps) | set(c_caps), key=str):
        bs, cs = b_caps.get(cap), c_caps.get(cap)
        if bs == cs:
            continue
        br, cr = PARITY_RANK.get(bs, 3), PARITY_RANK.get(cs, 3)
        direction = "regressed" if cr > br else "improved"
        if cr > br:
            worse = True
        else:
            better = True
        changes.append({"capability": cap, "baseline": bs, "candidate": cs, "change": direction})
    p = ParityDiff(bc, cc, {s: cc[s] - bc[s] for s in PARITY_RANK}, changes)
    if worse:
        p.change = "regressed"
        diff.regressions.append(f"parity dropped {bc['dropped']} -> {cc['dropped']}")
    elif better:
        p.change = "improved"
        diff.improvements.append(f"parity dropped {bc['dropped']} -> {cc['dropped']}")
    diff.parity = p


def _compare_timing(base: Path, cand: Path, diff: FixtureDiff) -> None:
    def stat(bundle: Path) -> dict:
        return _read_json(bundle / "manifest.json").get("stat_block") or {}

    bs, cs = stat(base), stat(cand)
    r = [float(bs.get("raster_ms", 0.0)), float(cs.get("raster_ms", 0.0))]
    e = [float(bs.get("export_ms", 0.0)), float(cs.get("export_ms", 0.0))]
    diff.timing = TimingDiff(r, e, round(r[1] - r[0], 3), round(e[1] - e[0], 3))


def _verify(bundle: Path) -> tuple[bool, list[str]]:
    try:
        result = verify_bundle(bundle)
    except (Scene2RenderError, ValueError, OSError) as exc:
        return False, [str(exc)]
    return bool(result["ok"]), list(result["errors"])


def _compare_verify(base: Path, cand: Path, diff: FixtureDiff) -> None:
    b_ok, b_err = _verify(base)
    c_ok, c_err = _verify(cand)
    diff.verify = VerifyDiff(b_ok, c_ok, b_err, c_err)
    if not b_ok:
        diff.regressions.append("baseline bundle fails verify")
    if not c_ok:
        diff.regressions.append("candidate bundle fails verify")


def _size(path: Path) -> int:
    return path.stat().st_size if path.is_file() else 0


def compare_bundles(fixture: str, base: Path, cand: Path, out_dir: Path | None = None) -> FixtureDiff:
    diff = FixtureDiff(fixture, "both")
    _compare_gate(base, cand, diff)
    _compare_pngs(base, cand, fixture, out_dir, diff)
    _compare_parity(base, cand, diff)
    _compare_timing(base, cand, diff)
    _compare_verify(base, cand, diff)
    diff.manifest_bytes = [_size(base / "manifest.json"), _size(cand / "manifest.json")]
    diff.parity_report_bytes = [_size(base / "parity_report.json"), _size(cand / "parity_report.json")]
    return diff


def remeasure(baseline: Path, candidate: Path, out_dir: Path | None = None) -> RemeasureResult:
    """Compare two snapshots: bundle dirs, directories of bundles, or scene fixture dirs."""
    out = Path(out_dir) if out_dir is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    b_snap = load_snapshot(Path(baseline), "baseline")
    try:
        c_snap = load_snapshot(Path(candidate), "candidate")
        try:
            fixtures: list[FixtureDiff] = []
            for name in sorted(set(b_snap.bundles) | set(c_snap.bundles)):
                bp, cp = b_snap.bundles.get(name), c_snap.bundles.get(name)
                if bp is None or cp is None:
                    side = "baseline_only" if cp is None else "candidate_only"
                    missing = FixtureDiff(name, side)
                    if cp is None:
                        missing.regressions.append("fixture missing from candidate")
                    fixtures.append(missing)
                    continue
                fixtures.append(compare_bundles(name, bp, cp, out))
        finally:
            c_snap.close()
    finally:
        b_snap.close()
    if not fixtures:
        raise Scene2RenderError("no fixtures to compare")
    return RemeasureResult(fixtures, out.name if out is not None else None)


def _delta(pair: list[int]) -> str:
    if len(pair) != 2:
        return "-"
    d = pair[1] - pair[0]
    return f"{d:+d}"


def format_table(result: RemeasureResult) -> str:
    rows = [("fixture", "gate", "err", "warn", "png", "parity", "drop", "verify", "manifest", "parity_json", "raster_ms", "export_ms")]
    for f in result.fixtures:
        if f.presence != "both":
            rows.append((f.fixture, f.presence, "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"))
            continue
        g, p, t, v = f.gate, f.parity, f.timing, f.verify
        assert g and p and t and v
        rows.append((
            f.fixture,
            g.change if g.baseline == g.candidate else f"{g.change} {g.baseline}->{g.candidate}",
            f"{g.errors[0]}->{g.errors[1]}",
            f"{g.warnings[0]}->{g.warnings[1]}",
            f"{f.png_changed}/{len(f.pngs)}",
            p.change,
            f"{p.baseline['dropped']}->{p.candidate['dropped']}",
            ("ok" if v.baseline_ok else "fail") + "/" + ("ok" if v.candidate_ok else "fail"),
            _delta(f.manifest_bytes),
            _delta(f.parity_report_bytes),
            f"{t.raster_ms_delta:+.1f}",
            f"{t.export_ms_delta:+.1f}",
        ))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(widths[i]) for i, c in enumerate(r)).rstrip() for r in rows]
    for f in result.fixtures:
        for png in f.pngs:
            if not png.pixels_equal:
                mae = "n/a" if png.mae is None else f"{png.mae:.4f}"
                mx = "n/a" if png.max_abs_diff is None else str(png.max_abs_diff)
                note = " size changed" if png.size_changed else ""
                if not (png.baseline_sha256 and png.candidate_sha256):
                    note += " missing on one side"
                lines.append(f"png {f.fixture} {png.file}: mae {mae} max {mx}{note}" + (f" -> {png.side_by_side}" if png.side_by_side else ""))
        if f.gate:
            for code in f.gate.codes_added:
                lines.append(f"gate {f.fixture}: +{code}")
            for code in f.gate.codes_removed:
                lines.append(f"gate {f.fixture}: -{code}")
        if f.parity:
            for c in f.parity.capability_changes:
                lines.append(f"parity {f.fixture}: {c['capability']} {c['baseline']} -> {c['candidate']} ({c['change']})")
    for r in result.regressions:
        lines.append(f"regression {r}")
    lines.append("result: " + ("no regressions" if result.ok else f"{len(result.regressions)} regression(s)"))
    return "\n".join(lines)

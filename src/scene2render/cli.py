"""Command line: ingest, gate, export, verify, redact, audit, remeasure."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scene2render import __version__
from scene2render.errors import Scene2RenderError
from scene2render.exporters.bundle import verify_bundle
from scene2render.trust import redact_bundle
from scene2render.factory import TARGETS, build_auditor, build_pipeline
from scene2render.render_settings import apply_cli_overrides
from scene2render.telemetry import recorded
from scene2render.remeasure import format_table, remeasure


def _print(data: dict, as_json: bool, lines: list[str]) -> None:
    if as_json:
        print(json.dumps(data, sort_keys=True))
    else:
        for line in lines:
            print(line)


def cmd_ingest(args: argparse.Namespace) -> int:
    pipe = build_pipeline(args.device)
    scene = pipe.ingest(Path(args.scene))
    doc = scene.to_dict()
    if args.output:
        Path(args.output).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _print(
        {"ok": True, "scene_id": scene.scene_id, "shots": len(scene.shots), "actors": len(scene.actors), "drift_tags": scene.drift_tags, "ir": doc if not args.output else None},
        args.json,
        [f"scene {scene.scene_id}: {len(scene.actors)} actors, {len(scene.shots)} shots"],
    )
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    pipe = build_pipeline(args.device)
    scene = pipe.ingest(Path(args.scene))
    report = pipe.gate(scene)
    lines = [f"scene {scene.scene_id}: {'pass' if report.passed else 'fail'} ({len(report.errors)} errors, {len(report.warnings)} warnings)"]
    for f in report.findings:
        lines.append(f"{f.severity} {f.gate} {f.shot} {f.code}: {f.message}")
    _print({"scene_id": scene.scene_id, **report.to_dict()}, args.json, lines)
    return 0 if report.passed else 1


def cmd_export(args: argparse.Namespace) -> int:
    device = args.device
    if device is None:
        device = "auto" if args.target == "blender_bpy" else "cpu"
    pipe = build_pipeline(device, target=args.target)
    scene = pipe.ingest(Path(args.scene))
    apply_cli_overrides(scene, fps=args.fps, aspect=args.aspect, size=args.size)
    report = pipe.gate(scene)
    bundle = pipe.export(
        scene,
        report,
        Path(args.output),
        signing_key=args.signing_key,
        license_id=args.license,
        attribution=args.attribution,
        usage_terms=args.usage_terms,
        image_format=args.image_format,
        video_format=args.video,
    )
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    data = {
        "ok": True,
        "bundle": str(bundle),
        "scene_id": scene.scene_id,
        "quarantined": manifest["quarantined"],
        "gate": report.to_dict(),
        "license": manifest["license"],
    }
    state = "quarantined" if manifest["quarantined"] else "ready"
    _print(data, args.json, [f"wrote {bundle.name}: {state}"])
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    result = verify_bundle(Path(args.bundle), args.signing_key, revoked_key_ids=args.revoked_key_id)
    lines = [f"{'ok' if result['ok'] else 'fail'} {result['bundle']}"]
    lines.extend(result["errors"])
    _print(result, args.json, lines)
    return 0 if result["ok"] else 1


def cmd_redact(args: argparse.Namespace) -> int:
    out_path = redact_bundle(
        Path(args.bundle),
        Path(args.out),
        fields=args.field,
        drop_paths=args.drop_path,
        drop_dialogue=bool(args.drop_dialogue),
        signing_key=args.signing_key,
    )
    manifest = json.loads((out_path / "manifest.json").read_text(encoding="utf-8"))
    redaction = manifest.get("redaction") or {}
    data = {
        "ok": True,
        "bundle": str(Path(args.bundle)),
        "out": str(out_path),
        "redaction": redaction,
    }
    _print(
        data,
        args.json,
        [f"wrote redacted bundle {out_path.name} (fields={len(redaction.get('fields', []))}, dropped={len(redaction.get('dropped_paths', []))})"],
    )
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    bundle = Path(args.bundle)
    frames = Path(args.frames) if args.frames else bundle / "renders"
    report = build_auditor().audit_frames(bundle, frames)
    data = {"bundle": bundle.name, "frames": frames.name, **report.to_dict()}
    lines = [f"{'pass' if report.passed else 'fail'} {bundle.name}: {report.summary['errors']} errors"]
    for f in report.findings:
        lines.append(f"{f.severity} {f.shot_id} {f.code}: {f.detail} (metric {f.metric:.3f}, threshold {f.threshold:g})")
    _print(data, args.json, lines)
    return 0 if report.passed else 1


def cmd_remeasure(args: argparse.Namespace) -> int:
    result = remeasure(Path(args.baseline), Path(args.candidate), Path(args.out) if args.out else None)
    if args.json:
        print(json.dumps(result.to_dict(), sort_keys=True))
    else:
        print(format_table(result))
    return 0 if result.ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scene2render", description="Spatial pre-flight and signed shot bundles.")
    parser.add_argument("--version", action="version", version=f"scene2render {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_json(p: argparse.ArgumentParser) -> None:
        p.add_argument("--json", action="store_true", help="print one JSON object")

    p = sub.add_parser("ingest", help="normalize a blocking file to Scene IR")
    p.add_argument("scene")
    p.add_argument("-o", "--output")
    p.add_argument("--device", default="cpu")
    add_json(p)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("gate", help="run continuity gates")
    p.add_argument("scene")
    p.add_argument("--device", default="cpu")
    add_json(p)
    p.set_defaults(func=cmd_gate)

    p = sub.add_parser("export", help="write a signed default-pass bundle")
    p.add_argument("scene")
    p.add_argument("-o", "--output", default="dist")
    p.add_argument("--device", default=None, help="compute device; blender_bpy accepts auto, cpu, cuda, optix (default auto)")
    p.add_argument("--target", default="animatronic", choices=TARGETS, help="export target (default animatronic)")
    p.add_argument("--signing-key")
    p.add_argument("--license")
    p.add_argument("--attribution")
    p.add_argument("--usage-terms")
    p.add_argument("--fps", type=float, default=None, help="output frame rate (default 24, or the scene render.fps)")
    p.add_argument("--aspect", default=None, help="output aspect, for example 16:9, 5:2, 9:16, 4:3, 1:1, 2.39:1, 21:9")
    p.add_argument("--size", default=None, help="exact output size WxH, for example 1920x1080")
    p.add_argument("--image-format", default="png", choices=("png", "jpeg"), help="preview image format (default png)")
    p.add_argument("--video", default="none", choices=("none", "mov", "mp4"), help="stitch 4D animatic video via ffmpeg (default none)")
    add_json(p)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("verify", help="verify a bundle offline")
    p.add_argument("bundle")
    p.add_argument("--signing-key")
    p.add_argument("--revoked-key-id", action="append", default=None, help="reject bundles signed with this key_id (repeatable)")
    add_json(p)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("redact", help="write a re-signed redacted copy of a bundle")
    p.add_argument("--bundle", required=True, help="source bundle directory")
    p.add_argument("--out", required=True, help="destination directory for redacted bundle")
    p.add_argument("--field", action="append", default=None, help="dotted field to redact in manifest/IR (repeatable)")
    p.add_argument("--drop-path", action="append", default=None, help="relative bundle path to drop (repeatable)")
    p.add_argument("--drop-dialogue", action="store_true", help="strip dialogue entries and .srt files")
    p.add_argument("--signing-key", help="signing key file for the redacted bundle")
    add_json(p)
    p.set_defaults(func=cmd_redact)

    p = sub.add_parser("audit", help="compare rendered frames against a bundle")
    p.add_argument("--bundle", required=True)
    p.add_argument("--frames", help="frames directory (default BUNDLE/renders)")
    add_json(p)
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("remeasure", help="compare baseline and candidate bundles (zero-token A/B)")
    p.add_argument("--baseline", required=True, help="bundle, directory of bundles, or scene fixtures")
    p.add_argument("--candidate", required=True, help="bundle, directory of bundles, or scene fixtures")
    p.add_argument("--out", help="directory for side-by-side PNGs of changed passes")
    add_json(p)
    p.set_defaults(func=cmd_remeasure)
    return parser


@recorded(__version__)
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Scene2RenderError as exc:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

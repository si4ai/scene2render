# scene2render

Scene blocking in, verified shot bundles out. `scene2render` is a deterministic spatial pre-flight, continuity compiler, and signed bundle exporter for shots that later go to a renderer or a video model.

It is not a video model, a DCC replacement, or a prompt wrapper.

## Problem

AI video generators often fail multi-subject perspective. In a two-shot, characters snap toward the camera instead of holding mutual eyelines or profiles, because the generator has no deterministic 3D spatial contract. Other shots (over-the-shoulder, whip pans, low angles, Dutch tilts, mirrors, cuts) add coordinate drift, unobserved disocclusion, and silent loss of lens or framing constraints.

`scene2render` separates deterministic spatial truth from appearance synthesis. It normalizes inputs into one canonical scene, checks framing and continuity on CPU before any expensive render, and exports a signed bundle that records every constraint a target could not honor.

## Default yes, with explicit downgrades

The architecture says yes to all eight scoping questions. Breadth lives in interfaces, adapters, and capability negotiation.

1. Lens and optic generality: non-linear and wide projections (fisheye, anamorphic, 360, mirrors and reflections) as well as pinhole cameras.
2. Cuts and continuous motion: hard-cut state resets and seamless match-cuts or dolly zooms.
3. Static and dynamic caches: persistent environments and moving, entering, or edited actors in one scene graph.
4. Unobserved geometry: every disocclusion mode (`lock_to_cache`, `per_shot_synth`, `hybrid_budgeted`).
5. Coordinate and scale authority: arbitrary upstream conventions (Y-up or Z-up, handedness, meters, centimeters, or feet) normalized by `FrameNormalizer`.
6. Instance-bound identity: appearance banks and costume states bound to instance IDs.
7. Cinematography and continuity rules: hard pre-render gates, with severity `error`, `warn`, or `allow_override` for intentional rule breaks.
8. Compute and backbone reality: frozen video backbones and fine-tuned control branches, on CPU, GPU, or edge budgets.

The caveat: when a target cannot honor one of these, it records a downgrade in `parity_report.json`. Each entry has a status (`exact`, `approximated`, or `dropped`), a provenance (`measured`, `computed`, `estimated`, or `downgraded`), and a confidence. A constraint is never silently treated as held.

## Core Scene IR

The core holds medium-neutral spatial primitives only: canonical right-handed, Y-up, meters and seconds; transforms; hulls; actors; cameras; shots; relations; provenance; lighting provenance; and disocclusion policy. Rigs, caches, and external targets sit behind adapters, so the IR does not bake in one representation.

```text
YAML/JSON blocking
  -> Ingestor
  -> FrameNormalizer (canonical frame, provenance, drift tags)
  -> SolverPlugin (rig_gaze)
  -> ContinuityGate (framing, axis_180)
  -> SpatialEmitter (default CPU animatronic pass)
  -> TargetExporter (signed bundle + parity_report.json)
```

`Pipeline` depends only on the abstract contracts in `scene2render.interfaces`: `Ingestor`, `FrameNormalizer`, `SolverPlugin`, `ContinuityGate`, `ComputeBackend`, `SpatialEmitter`, `TargetExporter`, and `PostAuditor`. `factory.py` is the only module that names concrete classes.

## Default renderer

The built-in renderer (`emitters/default_pass.py`) is a zero-license, deterministic CPU proxy. It proves geometry, visibility, and timing. It does not shade.

It writes flat color-coded instance ID and hull masks, a coarse depth map, a surface-normal proxy, semantic overlays (gaze rays, the 180-degree line, shot badges), and a frame-stamped contact-sheet animatic. Outputs are proxy rasters with provenance `computed`. No PBR, no inpainted disocclusion.

## Compute

CPU is the deterministic default. `ComputeBackend` is the hook for optional GPU backends (`cuda`, `mps`, `rocm`) behind the `gpu` extra. If a requested GPU backend is unavailable, the run falls back to CPU and records the device and the fallback in the manifest `stat_block`. Planned GPU work targets 8 GB consumer GPUs, with slim CPU and CUDA Docker images. Those backends and images are not in 0.1.0.

## Bundles

`export` writes `<out>/<scene_id>.default_pass.bundle/`:

```text
manifest.json              stat_block, SHA-256 file digests, creator license, signatures, compute_device
ir.scene.json              canonical Scene IR
parity_report.json         exact | approximated | dropped receipts
payload/                   proxy PNG passes and the contact sheet
telemetry/gate_log.ndjson  one record per gate finding
```

The creator owns the license. `license.id` is an SPDX identifier or a `LicenseRef-` custom reference, with optional `attribution` and `usage_terms`, taken from the scene file or from `--license`, `--attribution`, and `--usage-terms`.

Signing uses HMAC-SHA256 with a creator key file (`--signing-key`, or `SCENE2RENDER_SIGNING_KEY`). The key itself is never written into the bundle. Without a key, the bundle is still signed with a published development key (`dev-integrity`), which detects tampering but does not prove who created it. `verify` checks the signature, then every digest, and rejects paths that escape the bundle. Ed25519 signing and key rotation are later milestones.

## CLI

```text
scene2render ingest SCENE.yaml [-o ir.scene.json] [--json]
scene2render gate   SCENE.yaml [--json]
scene2render export SCENE.yaml [-o dist] [--signing-key KEY] [--license ID] [--json]
scene2render verify BUNDLE [--signing-key KEY] [--json]
```

Text output is the default. Every command accepts `--json`.

Exit codes: `0` ok, `1` gate failure or verification failure, `2` input or usage error.

### Local telemetry

Each `scene2render` invocation appends one JSON line to `aed/telemetry.jsonl` under the platform state directory: `${XDG_STATE_HOME:-~/.local/state}` on POSIX, and `%LOCALAPPDATA%` on Windows (fallback `~/.local/state` when that directory variable is unset). Set `AED_TELEMETRY_PATH=off` (or `0`, `false`, `none`) to disable it, or set it to a path to write there instead (the first non-empty entry separated by the platform path separator). Records contain `ts`, `tool`, `tool_version`, `cmd`, `exit_code`, `duration_ms`, `shown_bytes`, `raw_bytes`, `agent` and `host`. `cmd` contains only known command names, never arguments or options. `agent` comes from `AED_AGENT`, then `MILL_DESK`, or is empty. Records stay local and are not sent anywhere. Telemetry write failures are ignored and do not change output or the exit code. No telemetry flag is added, and `--help` does not mention it.

## Input

A blocking file is YAML or JSON:

```yaml
schema_version: "0.1"
scene_id: two_shot_dialogue
frame: {up: y_up, handedness: right, units: meters}
license: {id: CC-BY-4.0, attribution: Example Studio}
actors:
  - id: actor_a
    position: [-0.6, 0.0, 0.0]
    height: 1.7
    radius: 0.22
    look_at: actor_b
shots:
  - id: two_shot
    camera: {position: [0.0, 1.5, 4.0], look_at: [0.0, 1.3, 0.0], fov_y_deg: 40}
    subjects: [actor_a, actor_b]
axis: {subjects: [actor_a, actor_b]}
```

Actor `position` is the base center on the ground.

## Gates

- `framing`: each listed subject must be in front of the camera and inside the frame. A subject whose center is hidden by a nearer hull is reported.
- `axis_180`: consecutive shots of the same subject pair must keep the camera on the same side of the line of action. A camera that crosses the line flips screen direction and breaks the mutual eyeline.

A scene may set `severity_overrides` per gate (`error`, `warn`, `allow_override`). Any `error` finding quarantines the bundle. Dropped parity entries above the quarantine threshold also quarantine it.

## Schemas

- `schemas/scene_ir.v0.1.schema.json`
- `schemas/bundle_manifest.v0.1.schema.json`
- `schemas/parity_report.v0.1.schema.json`
- `schemas/migrations/upcast_ir.py` upcasts a draft (`0.0` or missing version) to `0.1`.

## Milestones

- 0.0.1 contracts and scaffold: README spec, abstract contracts, pipeline, factory, schemas, hygiene.
- 0.1.0 vertical slice: YAML blocking, normalizer, rig gaze, framing and 180-degree gates, default CPU renderer, signed and licensed bundles, CLI.
- 0.2.0 first external target and post-render audit. The target is chosen after 0.1.0.
- 0.3.0 motion, disocclusion, optics, a second target, optional CUDA backend, CPU and CUDA Docker images.
- 0.4.0 remaining post handoffs, payload redaction, key rotation and revocation.

## Development

```text
pip install -e ".[dev]"
pytest -q -n 2
python tools/hygiene.py
```

## License

The tool is MIT licensed. Bundles carry the creator's own license.

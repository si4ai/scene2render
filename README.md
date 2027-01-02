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

### Target: video_tensors

`export SCENE.yaml --target video_tensors -o dist` writes `<out>/<scene_id>.video_tensors.bundle/`, a signed, creator-licensed bundle of control tensors for video models:

```text
manifest.json                  stat_block, SHA-256 file digests, creator license, signatures
ir.scene.json                  canonical Scene IR
parity_report.json             exact | approximated | dropped receipts for this target
tensors/control_pack.npz       deterministic archive, keys <shot_id>/<array>
tensors/tensor_manifest.json   shapes, dtypes, ranges, shot order, frame rate, conventions, intended face sides
renders/<shot>_depth.png       depth preview
renders/<shot>_normal.png      normal preview
renders/<shot>_id.png          instance ID preview (the reference silhouette for audit)
renders/<shot>_contact_sheet.png  depth, normal, and ID side by side
renders/contact_sheet.png      ID passes of every shot in order
telemetry/gate_log.ndjson      one record per gate finding
```

Per shot, `control_pack.npz` holds `depth` [H, W] float32 in [0, 1] (1 is the nearest hit, 0 is background), `normal` [H, W, 3] float32 in [-1, 1] (world space), `id_mask` [H, W] uint8 (0 is background, then one index per instance), `camera_matrix` [4, 4] float32 (world-to-camera), and `gaze_rays` [N, 6] float32 (eye origin and gaze direction per actor). The default resolution is 320x180. The archive is written with fixed zip timestamps, so the same scene gives the same bytes.

Parity for this target: `depth_map`, `surface_normals`, `id_silhouette_mask`, `camera_extrinsics`, and `gaze_rays` are `exact`. `rig_skeleton_skinning` is `dropped`, because control tensors carry hull proxies and do not bind live skeletal rigs. `interactive_timeline_slots` is `dropped`, because each shot is one still.

### Target: blender_bpy

`export SCENE.yaml --target blender_bpy [--device auto|cpu|cuda|optix] -o dist` writes `<out>/<scene_id>.blender_bpy.bundle/`, a signed, creator-licensed bundle that drives a headless blender (cycles) render:

### Target: resolve_fusion

`export SCENE.yaml --target resolve_fusion -o dist` writes `<out>/<scene_id>.resolve_fusion.bundle/`, a signed, creator-licensed bundle with one davinci resolve / fusion composition per shot:

```text
manifest.json                  stat_block, SHA-256 file digests, creator license, signatures
ir.scene.json                  canonical Scene IR
parity_report.json             exact | approximated | dropped receipts for this target
blender/scene_payload.json     cameras, subjects, gaze markers, lights, and shots in blender coordinates
blender/render_scene.py        standalone headless blender script (uses only blender's bundled Python)
renders/<shot>_id.png          reference instance ID pass from the default CPU pass (audit reference)
renders/<shot>_render.png      reference overlay pass from the default CPU pass
telemetry/gate_log.ndjson      one record per gate finding
```

`scene_payload.json` converts Scene IR (right-handed, Y-up, meters) to blender (right-handed, Z-up, meters) with `(x, y, z) -> (x, -z, y)` and records that mapping. Each shot camera has a location, a rotation matrix whose columns are the camera's right, up, and back axes, a focal length derived from the vertical field of view and a 36 mm horizontal sensor, clip planes, and a resolution (180 px high, width from the aspect ratio). Subjects are the actor and prop hulls with base, center, bounds, size, and instance color. Each actor gets a gaze marker, and a fixed three-sun lighting rig stands in for the IR, which has no light positions.

`--device` defaults to `auto` for this target and is written into the payload. The script sets cycles, seed 0, fixed samples, no adaptive sampling, and no denoising. `auto` and `optix` try OptiX, then CUDA; `cuda` tries CUDA; `cpu` uses CPU. When blender reports no matching GPU, the script falls back to CPU. It writes `render_device.json` with the requested and used device.

Render on a workstation with blender installed, or in a container that has blender:

```text
cd dist/<scene_id>.blender_bpy.bundle/blender
blender --background --python render_scene.py -- --payload scene_payload.json --out ../../blender_frames --device auto
cd ../../..
scene2render audit --bundle dist/<scene_id>.blender_bpy.bundle --frames blender_frames
```

Each shot renders `<shot>_render.png` (lit) and `<shot>_id.png` (flat instance colors on the reference background). `audit` prefers `<shot>_id.png`. Writing blender output into the bundle's own `renders/` replaces the signed reference files, so `verify` then reports a digest mismatch; render to a separate directory instead.

Parity for this target: `camera_extrinsics`, `lens_focal_length`, and `subject_placement` are `exact`. `gpu_cycles_acceleration` is `approximated` for `auto`, `cuda`, and `optix`, because the GPU is chosen inside blender at render time, and `dropped` for `cpu`. `rig_skeleton_skinning` is `approximated`, because actors are proxy hulls. `interactive_timeline_slots` is `dropped`.

The test suite runs the emitted script against a mock `bpy` harness. The real headless render is an opt-in test, `pytest -m integration`, which skips when `blender` is not on `PATH`.

fusion/<shot>.comp             fusion node graph for one shot (lua-table text)
fusion/fusion_manifest.json    shots, frame ranges, cameras, focal lengths, subjects, nodes, links, conventions
renders/<shot>_id.png          reference instance ID pass from the default CPU pass (audit reference)
renders/<shot>_depth.png       depth preview
renders/<shot>_normal.png      normal preview
renders/<shot>_contact_sheet.png  depth, normal, and ID side by side
telemetry/gate_log.ndjson      one record per gate finding
```

Each `.comp` is a `Composition { ... }` table with `RenderRange = { 0, N }`, where `N` is the last frame of the shot duration at 24 fps. Its `Tools = ordered() { ... }` holds `Camera3D1`, one `Shape3D` proxy per actor and prop hull (`Shape3D_<id>`), `Merge3D1`, `Renderer3D1`, `Saver1`, and three `Loader` nodes (`Loader1` to `Loader3`) that point at the shot's reference ID, depth, and normal passes with paths relative to `fusion/`. `Merge3D1` takes every proxy and the camera, `Renderer3D1` renders the merge at 320 px high (width from the aspect ratio), and `Saver1` writes `<shot>_fusion.png`.

fusion 3D is right-handed and Y-up, the same as Scene IR, so coordinates are written unchanged. The camera node gets the shot camera position, and a rotation in degrees with order YXZ (yaw about Y, pitch about X, roll about Z) that turns the default fusion camera (looking down -Z) onto the shot direction, including roll. The focal length in mm comes from the vertical field of view and a 36 mm horizontal film back; the aperture is written in inches, the fusion unit. Capsule hulls become cylinders with the same radius and height, placed at the hull center; box hulls become cubes.

To use a comp in davinci resolve (for example resolve 20):

1. open or create a project and go to the fusion page, or add a fusion composition to the timeline on the edit page.
2. open the `.comp` file in a text editor, select all, and copy it.
3. click in the fusion node editor and paste. The nodes appear with their links.
4. check the `Loader` paths, which are relative to the bundle's `fusion/` directory, and set the `Saver1` output to a directory outside the bundle.
5. render the frame range, then audit the rendered frames:

```text
scene2render verify dist/<scene_id>.resolve_fusion.bundle
scene2render audit --bundle dist/<scene_id>.resolve_fusion.bundle --frames resolve_frames
```

Name rendered frames `<shot>_id.png` (flat instance colors) or `<shot>.png`. Writing resolve output into the bundle's own `renders/` replaces the signed reference files, so `verify` then reports a digest mismatch; render to a separate directory instead. The comps have been checked by a pure-Python lua-table reader in the test suite, not yet by an import into resolve.

Parity for this target: `camera_extrinsics`, `lens_focal_length`, `subject_placement`, and `compositing_node_graph` are `exact`. `subject_proxy_shape` is `approximated` when the scene has capsule hulls, because they become cylinders. `interactive_timeline_slots` is `approximated`, because each shot is one comp with a render range, not an edit timeline. `rig_skeleton_skinning` is `dropped`, because subjects are hull proxies. `gpu_cycles_acceleration` is `dropped`, because the comp uses the fusion OpenGL renderer.

### Post-render audit

`scene2render audit --bundle BUNDLE [--frames FRAMES]` compares rendered or generated frames against the bundle's `ir.scene.json` and reference ID passes. `--frames` defaults to `BUNDLE/renders`, which audits the bundle against itself. Frames are matched per shot by `<shot>_id.png`, `<shot>.id.png`, or `<shot>.png`.

`runtime/post_audit.py` defines `FrameAuditor` (a `PostAuditor`) and `DeterministicFrameAuditor`, which uses numpy and Pillow only:

- Silhouette alignment: IoU between the rendered foreground and the intended ID mask; blank, drifted, or occluded frames fail below 0.6.
- Left-right polarity: column profile correlation, and instance color order when the frame uses the ID palette, catch a mirrored frame or a wrong visible face side.
- Framing drift: subject centroid offset from the intended projection, failing above 0.08 of the frame.
- Cut-seam continuity: adjacent shots whose instance order or mirror state changes across the cut differently than intended.

The report has `passed`, `shots`, `findings` (`code`, `severity`, `shot_id`, `metric`, `threshold`, `detail`), and `summary`. Exit code is 0 when the audit passes and 1 when it has error findings.

The creator owns the license. `license.id` is an SPDX identifier or a `LicenseRef-` custom reference, with optional `attribution` and `usage_terms`, taken from the scene file or from `--license`, `--attribution`, and `--usage-terms`.

Signing uses HMAC-SHA256 with a creator key file (`--signing-key`, or `SCENE2RENDER_SIGNING_KEY`). The key itself is never written into the bundle. Without a key, the bundle is still signed with a published development key (`dev-integrity`), which detects tampering but does not prove who created it. `verify` checks the signature, then every digest, and rejects paths that escape the bundle. Ed25519 signing and key rotation are later milestones.

## CLI

```text
scene2render ingest SCENE.yaml [-o ir.scene.json] [--json]
scene2render gate   SCENE.yaml [--json]
scene2render export SCENE.yaml [-o dist] [--target animatronic|video_tensors|blender_bpy|resolve_fusion] [--device auto|cpu|cuda|optix] [--fps FPS] [--aspect RATIO] [--size WxH] [--signing-key KEY] [--license ID] [--json]
scene2render verify BUNDLE [--signing-key KEY] [--json]
scene2render audit --bundle BUNDLE [--frames FRAMES] [--json]
scene2render remeasure --baseline DIR --candidate DIR [--out DIFF_DIR] [--json]
```

Text output is the default. Every command accepts `--json`.

`--target` defaults to `animatronic`, the built-in default pass.

Exit codes: `0` ok, `1` gate failure, verification failure, or audit failure, `2` input or usage error.

### Local telemetry

Each `scene2render` invocation appends one JSON line to `aed/telemetry.jsonl` under the platform state directory: `${XDG_STATE_HOME:-~/.local/state}` on POSIX, and `%LOCALAPPDATA%` on Windows (fallback `~/.local/state` when that directory variable is unset). Set `AED_TELEMETRY_PATH=off` (or `0`, `false`, `none`) to disable it, or set it to a path to write there instead (the first non-empty entry separated by the platform path separator). Records contain `ts`, `tool`, `tool_version`, `cmd`, `exit_code`, `duration_ms`, `shown_bytes`, `raw_bytes`, `agent` and `host`. `cmd` contains only known command names, never arguments or options. `agent` comes from `AED_AGENT`, then `MILL_DESK`, or is empty. Records stay local and are not sent anywhere. Telemetry write failures are ignored and do not change output or the exit code. No telemetry flag is added, and `--help` does not mention it.

## Release remeasure

`remeasure` is a zero-token A/B check between two exported snapshots, for example the previous release and a candidate. It makes no network or model calls. Each side is one bundle, a directory of bundles, or a directory of YAML/JSON scene fixtures (exported by the installed version). Fixtures are matched by `scene_id`.

For each fixture it compares:

- gate verdict (`ready` or `quarantined`), error and warning counts, and finding codes, marked `regressed`, `improved`, or `unchanged`
- every PNG pass (`id`, `depth`, `normal`, `overlay`, `contact_sheet`): SHA-256, pixel mean absolute error, and max absolute difference. Only when pixels differ, and only with `--out`, it writes a labeled side-by-side `<fixture>_<pass>_ab.png`
- `parity_report.json`: `exact`, `approximated`, and `dropped` counts and per-capability status changes
- `stat_block` timing (`raster_ms`, `export_ms`) as deltas; timing noise never counts as a regression
- offline `verify` of both bundles, and byte deltas of `manifest.json` and `parity_report.json`

The default output is a compact table. `--json` prints one object. Exit `0` when nothing regressed, `1` on a gate regression, a parity downgrade regression, a fixture missing from the candidate, or a verify failure on either side, and `2` on an input error. Pixel changes are reported, not failed, so a reviewer only looks at the side-by-side images that were written.

```text
scene2render export tests/fixtures/two_shot_dialogue.yaml -o prev
scene2render remeasure --baseline prev --candidate cand --out diff
```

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


## Motion, disocclusion, and optics

A shot may list `keyframes`. Each keyframe has `frame` (a non-negative integer), `camera_pos`, and `look_at`, and may set `fov_deg`, `focus_distance`, `f_stop`, and `subject_offsets` (instance id to a meter offset from the rest position). Keyframes must be strictly increasing. `DeterministicMotionSolver` samples every frame from the first key to the last with smoothstep easing (linear is available) and returns the camera pose and subject positions per frame. A shot with fewer than two keyframes stays static, and scenes without keyframes export exactly as before.

`MotionContinuityGate` runs with the default gates and only inspects moving shots. It reports `camera_teleport` when one frame step is much longer than the shot's typical step, and `mid_shot_axis_crossed` when the sampled camera crosses the 180-degree line of action inside the shot.

`DepthIdDisocclusionSolver` compares consecutive sampled ID and depth frames. `disocclusion_mask` marks subject pixels that are newly revealed, and `occlusion_mask` marks subject pixels that are newly hidden. For a moving shot, `video_tensors` stores `<shot>/disocclusion_mask`, `<shot>/occlusion_mask`, and `<shot>/coc_map` in `tensors/control_pack.npz`, and writes `renders/<shot>_disocclusion.png`.

A camera may set `optics`: `focal_length_mm`, `sensor_width_mm`, `focus_distance_m`, `f_stop`, and `lens_model`. `compute_coc_map` returns the thin-lens circle of confusion in pixels. It is zero on the focus plane, grows away from it, and grows as the f-stop gets smaller. When a shot names thin-lens parameters, `blender_bpy` writes `dof.use_dof`, `focus_distance`, and `aperture_fstop` into `scene_payload.json`, the render script applies them, and `parity_report.json` records `lens_optics` as `exact`.

The golden fixture is `fixtures/dolly_reveal_optics.yaml`: a lateral dolly that reveals a background actor from behind a foreground pillar, with a focus pull at f/2.8.

## Frame rate and screen size

The default output is 24 fps and 320x180 (16:9). A scene can set:

```yaml
render:
  fps: 30
  aspect: "5:2"     # 16:9, 5:2, 9:16, 4:3, 1:1, 2.39:1, 21:9
  # or size: 1280x512
  # or width and height
```

`scene2render export` accepts `--fps`, `--aspect`, and `--size WxH`. CLI flags override the scene. An aspect without a size keeps the longer side at 320 px. An exact size is used as given.

The resolved width, height, and fps set the default pass PNG size, the `video_tensors` array shapes and `tensor_manifest.json` resolution and fps, the `blender_bpy` payload resolution and `render.fps`, and the `resolve_fusion` manifest, comp frame rate, render range, and `Renderer3D` width and height. `audit` compares frames at the reference pass size and reports `aspect_mismatch` when a frame's aspect differs from the reference.

## 4D animatronic, dialogue, scene config, and editorial handoffs

The built-in `default_pass` (`animatronic`) renderer renders true 4D (3D + time) articulated mannequins and 3D props with pixel-aligned `id`, `depth`, `normal`, and shaded preview passes, perspective floor grid, contact shadows, active-speaker 3D ground rings, and burned-in dialogue subtitles.

- **Optional `config` block:** `style` (`cel_outline` default, `storyboard_line`, `shaded_3d`), `color_space` (`srgb`, `rec709`, `linear`, `acescg`), `coordinates` (`units`, `up_axis`, `handedness`), `quality` (`seed`, `samples`, `preset`), `lighting` (key/fill/rim/ambient/background), and `tolerances` (safe margins, 180-degree leeway, audit thresholds).
- **Character `appearance`:** optional `outfit` (`casual`, `dress`, `coat`, `tunic`), `hair` (`none`, `short`, `long`, `bun`, `ponytail`), and extensible `accessories` (built-in 3D primitives for `necklace`, `hat`, `pirate_hat`, `glasses`, `eyepatch`, `scarf`, `backpack`, plus arbitrary custom strings preserved in IR and manifests).
- **Props, interactions, and dialogue:** `interactions` supports `hold`, `hand_off`, `place`, `look_at`, and `orbit` across `start_frame..end_frame`; `dialogue` accepts frame or second ranges, drives the active-speaker ground ring and subtitles, and emits `editorial/dialogue.srt`, `editorial/cut_list.edl`, and `editorial/timeline.otio.json`.
- **Frame sequences and timing:** the default animatic renders every frame of each shot and encodes one video frame per rendered frame. Dialogue specified with `start_s` or `end_s` is converted using the effective frame rate, including a CLI `--fps` override. Endpoints specified with `start_frame` or `end_frame` remain unchanged.
- **Identifiers:** scene, shot, actor, and prop identifiers contain 1-128 ASCII letters, digits, `_`, `-`, or `.`, and start with a letter, digit, or `_`. They cannot contain `..`, end with a dot, or be a reserved Windows device name. Ingestion and every exporter reject unsafe identifiers. Exporters also reject symbolic links, junctions, and hard-linked files inside an existing output bundle.
- **Media output:** `scene2render export` accepts `--image-format png|jpeg` and `--video none|mov|mp4` (uses `ffmpeg` when requested).
- **`adobe_slots` target:** emits `adobe/slot_manifest.json`, `adobe/build_comp.jsx`, editorial files, preview/id passes, and honest `parity_report.json` downgrades (schema-tested only; not live-app-verified).

The golden 4D fixture is `fixtures/mom_and_child.yaml`.

## Docker

```text
docker build -f docker/Dockerfile -t scene2render:cpu .
docker build -f docker/Dockerfile.gpu -t scene2render:gpu .
docker compose -f docker/compose.gpu.yml run --rm scene2render-gpu export /work/fixtures/dolly_reveal_optics.yaml --target blender_bpy -o /work/dist
```

The CPU image is `python:3.12-slim` with `scene2render` installed. The GPU image starts from an nvidia cuda runtime, installs headless blender, and expects the nvidia container toolkit (`gpus: all`).

## Milestones

- 0.0.1 contracts and scaffold: README spec, abstract contracts, pipeline, factory, schemas, hygiene.
- 0.1.0 vertical slice: YAML blocking, normalizer, rig gaze, framing and 180-degree gates, default CPU renderer, signed and licensed bundles, CLI.
- 0.2.0 first external target and post-render audit: `video_tensors` export and `scene2render audit`.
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

## World cache, lighting provenance, trust, and neural audit (0.2.0)

- **Disocclusion cache & policies (`scene2render.cache.disocclusion`):** `WorldCacheStore` stores baked reference pixels and coverage masks separately from `DisocclusionPolicyEngine`, which evaluates `lock_to_cache`, `per_shot_synth`, and `hybrid_budgeted` against an unobserved-fraction budget and overlays diagonal unknown-zone hatching via `hatch_unknown_zones`. Persistent cache writes refuse links that could redirect writes.
- **Lighting & IBL provenance (`scene2render.lighting`):** `resolve_lighting_provenance` resolves `baked`, `dynamic`, and `inferred` IBL provenance tags, confidence, intensity, and color temperature, and `lighting_parity_entry` records `lighting_ibl` honestly in `parity_report.json`.
- **Trust, key rotation, revocation, redaction, and optional Ed25519 (`scene2render.trust`):** `KeyRing` supports multi-key rotation and key revocation; `verify_bundle` / `scene2render verify --revoked-key-id ...` rejects tampered, unknown, or revoked keys; `redact_bundle` / `scene2render redact --bundle DIR --out DIR [--drop-dialogue] [--json]` strips requested fields/paths, recomputes digests, records a `redaction` receipt, and re-signs cleanly. Redaction requires a new or empty output directory that does not overlap the source bundle, and refuses links in either directory; existing bundles and other files are never deleted. Zero-dep HMAC-SHA256 remains the default; install `pip install "scene2render[trust]"` for optional Ed25519 asymmetric signing and verification.
- **Optional neural frame audit (`scene2render.runtime.neural_audit`):** `NeuralFrameAuditor(FrameAuditor)` runs `DeterministicFrameAuditor` first and optionally invokes an ONNX Runtime session (selecting `CUDAExecutionProvider` -> `DmlExecutionProvider` -> `CPUExecutionProvider`, installable via `pip install "scene2render[audit-gpu]"`) to flag `neural_pose_mismatch` and `neural_depth_drift`.

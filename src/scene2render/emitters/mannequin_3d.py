"""True 4D (3D + time) vectorized CPU articulated mannequin & prop renderer."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from scene2render.ir.models import Actor, DialogueLine, Hull, Interaction, SceneIR, Shot, Vec3
from scene2render.ir.visibility import camera_basis
from scene2render.solvers.motion import DeterministicMotionSolver, shot_at_sample

STUDIO_PALETTE: tuple[tuple[int, int, int], ...] = (
    (206, 108, 92),   # warm terracotta
    (82, 134, 178),   # slate blue
    (96, 158, 124),   # sage green
    (204, 156, 74),   # warm ochre
    (144, 108, 168),  # muted plum
    (76, 154, 162),   # studio teal
)
SKIN_RGB = (238, 212, 190)
HAIR_RGB = (58, 44, 36)
PANTS_RGB = (72, 82, 98)
INK_RGB = (24, 26, 32)
GOLD_RGB = (244, 194, 58)
SPEAKER_RING_RGB = (250, 184, 42)


@dataclass(frozen=True)
class Prim:
    kind: str  # "sphere" | "capsule" | "box"
    instance_id: str
    color_rgb: tuple[int, int, int]
    part_id: int
    p0: Vec3 = (0.0, 0.0, 0.0)
    p1: Vec3 = (0.0, 0.0, 0.0)
    radius: float = 0.1
    lo: Vec3 = (0.0, 0.0, 0.0)
    hi: Vec3 = (0.0, 0.0, 0.0)


@dataclass
class FrameState:
    frame: int
    shot: Shot
    actor_pos: dict[str, Vec3]
    actor_facing: dict[str, Vec3]
    prop_pos: dict[str, Vec3]
    hand_targets: dict[str, Vec3]
    active_dialogue: list[DialogueLine]
    active_speakers: set[str]


def _studio_color(instance_id: str, override: tuple[int, int, int] | None = None) -> tuple[int, int, int]:
    if override is not None:
        return override
    digest = hashlib.sha256(instance_id.encode("utf-8")).digest()
    return STUDIO_PALETTE[digest[0] % len(STUDIO_PALETTE)]


def _norm_xz(v: Vec3) -> Vec3:
    m = math.hypot(v[0], v[2])
    if m < 1e-9:
        return (0.0, 0.0, -1.0)
    return (v[0] / m, 0.0, v[2] / m)


def _vadd(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vsub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vscale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _vlerp(a: Vec3, b: Vec3, u: float) -> Vec3:
    return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u)


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _actor_hand_anchor(pos: Vec3, facing: Vec3, height: float) -> Vec3:
    fwd = _norm_xz(facing)
    right = (-fwd[2], 0.0, fwd[0])
    return (
        pos[0] + fwd[0] * 0.28 * height + right[0] * 0.08 * height,
        pos[1] + 0.56 * height,
        pos[2] + fwd[2] * 0.28 * height + right[2] * 0.08 * height,
    )


def resolve_frame_state(scene: SceneIR, shot: Shot, frame_idx: int) -> FrameState:
    """Resolve camera, actor poses, prop positions, interactions, and dialogue at frame_idx."""
    active_scene = scene
    active_shot = shot
    if shot.has_motion:
        samples = DeterministicMotionSolver().sample_shot_frames(scene, shot)
        chosen = samples[0]
        for sample in samples:
            if sample.frame <= frame_idx:
                chosen = sample
            else:
                break
        active_scene, active_shot = shot_at_sample(scene, shot, chosen)

    actor_pos: dict[str, Vec3] = {}
    actor_facing: dict[str, Vec3] = {}
    for actor in active_scene.actors:
        actor_pos[actor.id] = actor.hull.transform.position
        actor_facing[actor.id] = _norm_xz(actor.facing)

    prop_pos: dict[str, Vec3] = {}
    for hull in active_scene.hulls:
        prop_pos[hull.id] = hull.transform.position

    hand_targets: dict[str, Vec3] = {}
    interactions = scene.all_interactions(shot)
    for inter in interactions:
        _apply_interaction(scene, inter, frame_idx, actor_pos, actor_facing, prop_pos, hand_targets)

    dialogue = scene.all_dialogue(shot)
    active_dialogue = [d for d in dialogue if d.start_frame <= frame_idx <= d.end_frame]
    active_speakers = {d.speaker for d in active_dialogue}
    return FrameState(
        frame=frame_idx,
        shot=active_shot,
        actor_pos=actor_pos,
        actor_facing=actor_facing,
        prop_pos=prop_pos,
        hand_targets=hand_targets,
        active_dialogue=active_dialogue,
        active_speakers=active_speakers,
    )


def _apply_interaction(
    scene: SceneIR,
    inter: Interaction,
    frame_idx: int,
    actor_pos: dict[str, Vec3],
    actor_facing: dict[str, Vec3],
    prop_pos: dict[str, Vec3],
    hand_targets: dict[str, Vec3],
) -> None:
    if frame_idx < inter.start_frame or frame_idx > inter.end_frame:
        if inter.kind == "hand_off" and frame_idx > inter.end_frame and inter.target_actor_id:
            tgt = scene.actor(inter.target_actor_id)
            if tgt and tgt.id in actor_pos and inter.prop_id in prop_pos:
                prop_pos[inter.prop_id] = _actor_hand_anchor(actor_pos[tgt.id], actor_facing[tgt.id], tgt.hull.height)
        elif inter.kind == "place" and frame_idx > inter.end_frame and inter.position is not None:
            if inter.prop_id in prop_pos:
                prop_pos[inter.prop_id] = inter.position
        return

    actor = scene.actor(inter.actor_id)
    if actor is None or actor.id not in actor_pos:
        return
    span = max(1, inter.end_frame - inter.start_frame)
    u = _smoothstep((frame_idx - inter.start_frame) / span)
    a_hand = _actor_hand_anchor(actor_pos[actor.id], actor_facing[actor.id], actor.hull.height)

    if inter.kind == "hold" and inter.prop_id in prop_pos:
        prop_pos[inter.prop_id] = a_hand
        hand_targets[actor.id] = a_hand
    elif inter.kind == "hand_off" and inter.prop_id in prop_pos and inter.target_actor_id:
        tgt = scene.actor(inter.target_actor_id)
        if tgt and tgt.id in actor_pos:
            b_hand = _actor_hand_anchor(actor_pos[tgt.id], actor_facing[tgt.id], tgt.hull.height)
            mid = _vlerp(a_hand, b_hand, u)
            arc = (mid[0], mid[1] + 0.08 * math.sin(math.pi * u), mid[2])
            prop_pos[inter.prop_id] = arc
            hand_targets[actor.id] = arc
            hand_targets[tgt.id] = arc
    elif inter.kind == "place" and inter.prop_id in prop_pos and inter.position is not None:
        mid = _vlerp(a_hand, inter.position, u)
        prop_pos[inter.prop_id] = mid
        hand_targets[actor.id] = mid
    elif inter.kind == "look_at":
        target_pos = prop_pos.get(inter.prop_id) or actor_pos.get(inter.prop_id)
        if target_pos is not None:
            actor_facing[actor.id] = _norm_xz(_vsub(target_pos, actor_pos[actor.id]))
    elif inter.kind == "orbit" and inter.prop_id in prop_pos:
        lin_u = (frame_idx - inter.start_frame) / span
        turns = inter.turns if inter.turns is not None else 1.0
        radius = inter.radius if inter.radius is not None else 0.7
        h_off = inter.height_offset if inter.height_offset is not None else 0.25
        angle = 2.0 * math.pi * turns * lin_u
        apos = actor_pos[actor.id]
        cy = apos[1] + actor.hull.height + h_off + 0.05 * math.sin(2.0 * angle)
        prop_pos[inter.prop_id] = (apos[0] + radius * math.cos(angle), cy, apos[2] + radius * math.sin(angle))


def build_actor_prims(
    actor: Actor,
    base_pos: Vec3,
    facing: Vec3,
    hand_target: Vec3 | None,
    part_offset: int,
) -> tuple[list[Prim], int]:
    """Build articulated 3D mannequin primitives scaled by actor height, outfit, hair, and accessories."""
    prims: list[Prim] = []
    pid = part_offset

    def add(kind: str, color: tuple[int, int, int], **kw: Any) -> None:
        nonlocal pid
        prims.append(Prim(kind=kind, instance_id=actor.id, color_rgb=color, part_id=pid, **kw))
        pid += 1

    h = max(0.5, float(actor.hull.height))
    fwd = _norm_xz(facing)
    right = (-fwd[2], 0.0, fwd[0])
    outfit_rgb = _studio_color(actor.id, actor.appearance.color_rgb or actor.hull.color_rgb)

    def pt(r: float, y: float, f: float) -> Vec3:
        return (
            base_pos[0] + right[0] * r * h + fwd[0] * f * h,
            base_pos[1] + y * h,
            base_pos[2] + right[2] * r * h + fwd[2] * f * h,
        )

    # Legs & feet
    for s in (-1.0, 1.0):
        add("capsule", PANTS_RGB, p0=pt(s * 0.068, 0.04, 0.0), p1=pt(s * 0.062, 0.46, 0.0), radius=0.045 * h)
        add("capsule", (48, 52, 60), p0=pt(s * 0.068, 0.025, -0.01), p1=pt(s * 0.068, 0.025, 0.075), radius=0.026 * h)

    # Torso & outfit silhouette
    outfit = actor.appearance.outfit
    if outfit == "dress":
        add("capsule", outfit_rgb, p0=pt(0.0, 0.34, 0.0), p1=pt(0.0, 0.48, 0.0), radius=0.145 * h)
        add("capsule", outfit_rgb, p0=pt(0.0, 0.48, 0.0), p1=pt(0.0, 0.60, 0.0), radius=0.115 * h)
        add("capsule", outfit_rgb, p0=pt(0.0, 0.60, 0.0), p1=pt(0.0, 0.74, 0.0), radius=0.105 * h)
    elif outfit == "coat":
        add("capsule", outfit_rgb, p0=pt(0.0, 0.38, 0.0), p1=pt(0.0, 0.74, 0.0), radius=0.128 * h)
    elif outfit == "tunic":
        add("capsule", outfit_rgb, p0=pt(0.0, 0.44, 0.0), p1=pt(0.0, 0.74, 0.0), radius=0.118 * h)
    else:
        add("capsule", outfit_rgb, p0=pt(0.0, 0.50, 0.0), p1=pt(0.0, 0.74, 0.0), radius=0.108 * h)

    # Neck, head, and clear facing cue (nose + eyes)
    add("capsule", SKIN_RGB, p0=pt(0.0, 0.76, 0.0), p1=pt(0.0, 0.83, 0.0), radius=0.036 * h)
    add("sphere", SKIN_RGB, p0=pt(0.0, 0.90, 0.0), radius=0.082 * h)
    add("sphere", (215, 178, 152), p0=pt(0.0, 0.895, 0.082), radius=0.017 * h)
    for s in (-1.0, 1.0):
        add("sphere", INK_RGB, p0=pt(s * 0.028, 0.912, 0.072), radius=0.011 * h)

    # Arms (right arm reaches toward hand_target when active)
    l_sh = pt(-0.145, 0.73, 0.0)
    l_el = pt(-0.175, 0.58, 0.02)
    l_ha = pt(-0.155, 0.46, 0.06)
    add("capsule", outfit_rgb, p0=l_sh, p1=l_el, radius=0.034 * h)
    add("capsule", SKIN_RGB, p0=l_el, p1=l_ha, radius=0.029 * h)

    r_sh = pt(0.145, 0.73, 0.0)
    if hand_target is not None:
        mid = _vlerp(r_sh, hand_target, 0.52)
        r_el = (mid[0], mid[1] - 0.05 * h, mid[2])
        r_ha = hand_target
    else:
        r_el = pt(0.175, 0.58, 0.02)
        r_ha = pt(0.155, 0.46, 0.06)
    add("capsule", outfit_rgb, p0=r_sh, p1=r_el, radius=0.034 * h)
    add("capsule", SKIN_RGB, p0=r_el, p1=r_ha, radius=0.029 * h)

    # Hair
    hair = actor.appearance.hair
    if hair != "none":
        add("sphere", HAIR_RGB, p0=pt(0.0, 0.922, -0.016), radius=0.084 * h)
    if hair == "bun":
        add("sphere", HAIR_RGB, p0=pt(0.0, 0.965, -0.088), radius=0.048 * h)
    elif hair == "ponytail":
        add("capsule", HAIR_RGB, p0=pt(0.0, 0.91, -0.085), p1=pt(0.0, 0.76, -0.125), radius=0.034 * h)
    elif hair == "long":
        add("capsule", HAIR_RGB, p0=pt(0.0, 0.90, -0.05), p1=pt(0.0, 0.73, -0.07), radius=0.072 * h)

    # Accessories (built-in 3D primitives; unknown custom strings are silently preserved in IR/manifests)
    for acc in actor.appearance.accessories:
        key = acc.strip().lower()
        if key == "necklace":
            for ang in (-0.7, -0.35, 0.0, 0.35, 0.7):
                add("sphere", GOLD_RGB, p0=pt(0.078 * math.sin(ang), 0.762 - 0.024 * math.cos(ang), 0.104 * math.cos(ang)), radius=0.015 * h)
            add("sphere", GOLD_RGB, p0=pt(0.0, 0.724, 0.112), radius=0.022 * h)
        elif key == "backpack":
            lo = pt(-0.095, 0.50, -0.195)
            hi = pt(0.095, 0.72, -0.085)
            b_lo = (min(lo[0], hi[0]), min(lo[1], hi[1]), min(lo[2], hi[2]))
            b_hi = (max(lo[0], hi[0]), max(lo[1], hi[1]), max(lo[2], hi[2]))
            add("box", (214, 152, 58), lo=b_lo, hi=b_hi)
            add("capsule", (176, 118, 42), p0=pt(0.0, 0.70, -0.14), p1=pt(0.0, 0.56, -0.15), radius=0.055 * h)
        elif key == "hat":
            add("capsule", (74, 88, 116), p0=pt(0.0, 0.965, 0.0), p1=pt(0.0, 0.975, 0.0), radius=0.115 * h)
            add("sphere", (74, 88, 116), p0=pt(0.0, 0.995, 0.0), radius=0.074 * h)
        elif key == "pirate_hat":
            add("capsule", (38, 40, 48), p0=pt(-0.11, 0.97, 0.0), p1=pt(0.11, 0.97, 0.0), radius=0.055 * h)
            add("sphere", (38, 40, 48), p0=pt(0.0, 1.01, -0.005), radius=0.078 * h)
            add("sphere", GOLD_RGB, p0=pt(0.0, 0.995, 0.072), radius=0.022 * h)
        elif key == "glasses":
            for s in (-1.0, 1.0):
                add("sphere", (44, 52, 66), p0=pt(s * 0.032, 0.912, 0.078), radius=0.021 * h)
            add("capsule", (44, 52, 66), p0=pt(-0.02, 0.912, 0.082), p1=pt(0.02, 0.912, 0.082), radius=0.007 * h)
        elif key == "eyepatch":
            add("sphere", (28, 30, 36), p0=pt(0.030, 0.912, 0.078), radius=0.022 * h)
            add("capsule", (28, 30, 36), p0=pt(0.030, 0.915, 0.075), p1=pt(-0.068, 0.955, 0.035), radius=0.008 * h)
        elif key == "scarf":
            add("capsule", (196, 68, 72), p0=pt(-0.055, 0.785, 0.02), p1=pt(0.055, 0.785, 0.02), radius=0.038 * h)
            add("capsule", (196, 68, 72), p0=pt(-0.04, 0.77, 0.07), p1=pt(-0.05, 0.64, 0.095), radius=0.026 * h)

    return prims, pid


def build_prop_prims(hull: Hull, pos: Vec3, part_offset: int) -> tuple[list[Prim], int]:
    """Build 3D primitives for a scene prop/furniture/companion object."""
    prims: list[Prim] = []
    pid = part_offset
    sx, sy, sz = hull.size[0] * hull.transform.scale[0], hull.size[1] * hull.transform.scale[1], hull.size[2] * hull.transform.scale[2]
    color = _studio_color(hull.id, hull.color_rgb)
    shape = hull.shape.lower()
    is_table = shape == "table" or "table" in hull.id.lower()

    if is_table:
        wood = hull.color_rgb or (178, 138, 96)
        top_t = max(0.04, sy * 0.10)
        lo = (pos[0] - sx / 2, pos[1] + sy - top_t, pos[2] - sz / 2)
        hi = (pos[0] + sx / 2, pos[1] + sy, pos[2] + sz / 2)
        prims.append(Prim("box", hull.id, wood, pid, lo=lo, hi=hi))
        pid += 1
        leg_r = max(0.022, min(sx, sz) * 0.045)
        for dx in (-sx / 2 + leg_r * 1.8, sx / 2 - leg_r * 1.8):
            for dz in (-sz / 2 + leg_r * 1.8, sz / 2 - leg_r * 1.8):
                prims.append(
                    Prim("capsule", hull.id, (142, 108, 74), pid, p0=(pos[0] + dx, pos[1], pos[2] + dz), p1=(pos[0] + dx, pos[1] + sy - top_t, pos[2] + dz), radius=leg_r)
                )
                pid += 1
    elif shape == "sphere":
        r = max(0.04, min(sx, sy, sz) / 2.0)
        prims.append(Prim("sphere", hull.id, color, pid, p0=(pos[0], pos[1] + r, pos[2]), radius=r))
        pid += 1
    elif shape in {"cylinder", "capsule", "cup"} or "cup" in hull.id.lower():
        r = max(0.035, hull.radius if shape == "capsule" else min(sx, sz) / 2.0)
        hh = max(r * 2.0, hull.height if shape == "capsule" else sy)
        prims.append(Prim("capsule", hull.id, color, pid, p0=(pos[0], pos[1] + r, pos[2]), p1=(pos[0], pos[1] + hh - r, pos[2]), radius=r))
        pid += 1
    else:
        lo = (pos[0] - sx / 2, pos[1], pos[2] - sz / 2)
        hi = (pos[0] + sx / 2, pos[1] + sy, pos[2] + sz / 2)
        prims.append(Prim("box", hull.id, color, pid, lo=lo, hi=hi))
        pid += 1
    return prims, pid


def _hit_sphere(origin: np.ndarray, dirs: np.ndarray, center: Vec3, radius: float):
    oc = origin - np.array(center, dtype=float)
    b = np.einsum("...i,i->...", dirs, oc)
    c = float(np.dot(oc, oc) - radius * radius)
    disc = b * b - c
    valid = disc >= 0.0
    sqrt_d = np.sqrt(np.where(valid, disc, 0.0))
    t = -b - sqrt_d
    t = np.where(t > 1e-4, t, -b + sqrt_d)
    hit = valid & (t > 1e-4)
    p = origin + dirs * np.where(hit, t, 0.0)[..., None]
    n = (p - np.array(center, dtype=float)) / max(radius, 1e-9)
    return hit, t, n


def _hit_capsule(origin: np.ndarray, dirs: np.ndarray, p0: Vec3, p1: Vec3, radius: float):
    a = np.array(p0, dtype=float)
    b = np.array(p1, dtype=float)
    ba = b - a
    ba_len2 = float(np.dot(ba, ba))
    if ba_len2 < 1e-10:
        return _hit_sphere(origin, dirs, p0, radius)
    oa = origin - a
    b_d = np.einsum("...i,i->...", dirs, ba)
    b_oa = float(np.dot(ba, oa))
    d_oa = np.einsum("...i,i->...", dirs, oa)
    oa2 = float(np.dot(oa, oa))

    ca = ba_len2 - b_d * b_d
    cb = ba_len2 * d_oa - b_oa * b_d
    cc = ba_len2 * (oa2 - radius * radius) - b_oa * b_oa
    disc = cb * cb - ca * cc
    cyl_ok = (disc >= 0.0) & (ca > 1e-10)
    t_cyl = (-cb - np.sqrt(np.where(cyl_ok, disc, 0.0))) / np.where(cyl_ok, ca, 1.0)
    y_cyl = b_oa + t_cyl * b_d
    hit_cyl = cyl_ok & (t_cyl > 1e-4) & (y_cyl >= 0.0) & (y_cyl <= ba_len2)

    h0, t0, n0 = _hit_sphere(origin, dirs, p0, radius)
    h1, t1, n1 = _hit_sphere(origin, dirs, p1, radius)

    best_t = np.where(hit_cyl, t_cyl, np.inf)
    hit = hit_cyl.copy()
    p_cyl = origin + dirs * np.where(hit_cyl, t_cyl, 0.0)[..., None]
    s_cyl = np.clip(y_cyl / ba_len2, 0.0, 1.0)
    closest = a + s_cyl[..., None] * ba
    n_best = (p_cyl - closest) / max(radius, 1e-9)

    use0 = h0 & (t0 < best_t)
    best_t = np.where(use0, t0, best_t)
    hit = hit | use0
    n_best = np.where(use0[..., None], n0, n_best)

    use1 = h1 & (t1 < best_t)
    best_t = np.where(use1, t1, best_t)
    hit = hit | use1
    n_best = np.where(use1[..., None], n1, n_best)
    return hit, best_t, n_best


def _hit_box(origin: np.ndarray, dirs: np.ndarray, lo: Vec3, hi: Vec3):
    tmin = np.zeros(dirs.shape[:2])
    tmax = np.full(dirs.shape[:2], np.inf)
    for i in range(3):
        d = dirs[..., i]
        o = origin[i]
        parallel = np.abs(d) < 1e-12
        safe = np.where(parallel, 1.0, d)
        t1 = (lo[i] - o) / safe
        t2 = (hi[i] - o) / safe
        t_near = np.minimum(t1, t2)
        t_far = np.maximum(t1, t2)
        inside = (o >= lo[i]) & (o <= hi[i])
        t_near = np.where(parallel, np.where(inside, -np.inf, np.inf), t_near)
        t_far = np.where(parallel, np.where(inside, np.inf, -np.inf), t_far)
        tmin = np.maximum(tmin, t_near)
        tmax = np.minimum(tmax, t_far)
    hit = (tmax >= tmin) & (tmax >= 0.0) & np.isfinite(tmin)
    t = np.where(tmin > 1e-4, tmin, tmax)
    hit = hit & (t > 1e-4)
    p = origin + dirs * np.where(hit, t, 0.0)[..., None]
    dist = np.stack([
        np.abs(p[..., 0] - lo[0]), np.abs(p[..., 0] - hi[0]),
        np.abs(p[..., 1] - lo[1]), np.abs(p[..., 1] - hi[1]),
        np.abs(p[..., 2] - lo[2]), np.abs(p[..., 2] - hi[2]),
    ], axis=-1)
    face = np.argmin(dist, axis=-1)
    normals = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]], dtype=float)
    return hit, t, normals[face]


def _light_dir(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    v = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)], dtype=float)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _render_background_and_floor(
    origin: np.ndarray,
    dirs: np.ndarray,
    scene: SceneIR,
    state: FrameState,
    style: str,
) -> np.ndarray:
    h, w = dirs.shape[:2]
    bg_rgb = np.array((248, 245, 236) if style == "storyboard_line" else scene.config.lighting.background_rgb, dtype=float)
    horizon_rgb = bg_rgb * 0.89
    ys = np.linspace(0.0, 1.0, h)[:, None, None]
    img = bg_rgb * (1.0 - ys) + horizon_rgb * ys
    img = np.broadcast_to(img, (h, w, 3)).copy()

    # Perspective ground plane y = 0
    dy = dirs[..., 1]
    hit_floor = (dy < -1e-4) & (origin[1] > 0.0)
    t_floor = np.where(hit_floor, -origin[1] / np.where(hit_floor, dy, -1.0), np.inf)
    hit_floor = hit_floor & (t_floor > 0.0) & (t_floor < 60.0)
    fx = origin[0] + dirs[..., 0] * np.where(hit_floor, t_floor, 0.0)
    fz = origin[2] + dirs[..., 2] * np.where(hit_floor, t_floor, 0.0)

    fade = np.exp(-np.where(hit_floor, t_floor, 60.0) / 16.0)
    floor_base = np.array((242, 238, 228) if style == "storyboard_line" else (206, 211, 218), dtype=float)
    gx = np.abs(fx - np.round(fx * 2.0) / 2.0)
    gz = np.abs(fz - np.round(fz * 2.0) / 2.0)
    minor = (gx < 0.016) | (gz < 0.016)
    major = (np.abs(fx - np.round(fx)) < 0.022) | (np.abs(fz - np.round(fz)) < 0.022)
    grid_line = np.where(major, 0.28, np.where(minor, 0.13, 0.0)) * fade

    floor_col = floor_base[None, None, :] * (1.0 - grid_line[..., None]) + np.array([115.0, 122.0, 134.0]) * grid_line[..., None]
    floor_col = floor_col * fade[..., None] + horizon_rgb * (1.0 - fade[..., None])

    # Projected elliptical contact shadows under actors & props
    shadow = np.ones((h, w), dtype=float)
    for actor in scene.actors:
        ap = state.actor_pos[actor.id]
        r = max(0.24, actor.hull.height * 0.22)
        d2 = ((fx - (ap[0] - 0.08)) / r) ** 2 + ((fz - (ap[2] - 0.06)) / (r * 0.85)) ** 2
        shadow = np.minimum(shadow, 1.0 - 0.34 * np.exp(-d2 * 1.4))
    for hull in scene.hulls:
        pp = state.prop_pos[hull.id]
        if pp[1] > 0.65:
            continue
        r = max(0.16, max(hull.size[0], hull.size[2]) * 0.55)
        d2 = ((fx - pp[0]) / r) ** 2 + ((fz - pp[2]) / r) ** 2
        shadow = np.minimum(shadow, 1.0 - 0.26 * np.exp(-d2 * 1.6))
    floor_col = floor_col * shadow[..., None]

    # Active speaker 3D perspective ground ring on y = 0
    for sid in state.active_speakers:
        if sid not in state.actor_pos:
            continue
        ap = state.actor_pos[sid]
        actor = scene.actor(sid)
        ring_r = max(0.32, (actor.hull.height if actor else 1.6) * 0.24)
        dist = np.hypot(fx - ap[0], fz - ap[2])
        ring_fill = hit_floor & (np.abs(dist - ring_r) <= 0.045)
        ring_edge = hit_floor & ((np.abs(dist - (ring_r + 0.052)) <= 0.015) | (np.abs(dist - (ring_r - 0.052)) <= 0.015))
        floor_col = np.where(ring_fill[..., None], np.array(SPEAKER_RING_RGB, dtype=float), floor_col)
        floor_col = np.where(ring_edge[..., None], np.array(INK_RGB, dtype=float), floor_col)

    return np.where(hit_floor[..., None], floor_col, img)


def _apply_ink_outlines(
    rgb: np.ndarray,
    best_inst: np.ndarray,
    best_part: np.ndarray,
    best_t: np.ndarray,
    best_n: np.ndarray,
    hit_any: np.ndarray,
) -> np.ndarray:
    """Detect silhouette, instance, depth-discontinuity, and crease edges for cel/storyboard outlines."""
    h, w = hit_any.shape
    safe_t = np.where(hit_any, best_t, 0.0)
    edge = np.zeros((h, w), dtype=bool)
    for dy, dx in ((0, 1), (1, 0)):
        i0 = best_inst[: h - dy, : w - dx]
        i1 = best_inst[dy:, dx:]
        p0 = best_part[: h - dy, : w - dx]
        p1 = best_part[dy:, dx:]
        h0 = hit_any[: h - dy, : w - dx]
        h1 = hit_any[dy:, dx:]
        t0 = safe_t[: h - dy, : w - dx]
        t1 = safe_t[dy:, dx:]
        n0 = best_n[: h - dy, : w - dx]
        n1 = best_n[dy:, dx:]

        sil = (i0 != i1) & (h0 | h1)
        both = h0 & h1
        depth_jump = both & (np.abs(t0 - t1) / np.maximum(np.minimum(t0, t1), 0.1) > 0.055)
        part_seam = both & (p0 != p1) & (np.abs(t0 - t1) > 0.03)
        crease = both & (np.sum(n0 * n1, axis=-1) < 0.28)
        e = sil | depth_jump | part_seam | crease
        edge[: h - dy, : w - dx] |= e
    return np.where(edge[..., None], np.array(INK_RGB, dtype=float), rgb)


def _draw_slate_and_subtitles(
    image: Image.Image,
    scene: SceneIR,
    state: FrameState,
    total_frames: int,
) -> Image.Image:
    w, h = image.size
    overlay = image.convert("RGBA")
    draw = ImageDraw.Draw(overlay)

    # Top slate bar
    slate_h = max(16, min(26, h // 10))
    draw.rectangle([(0, 0), (w, slate_h)], fill=(18, 22, 28, 190))
    fps = scene.render.fps
    fps_txt = f"{int(fps)}" if float(fps).is_integer() else f"{fps:g}"
    opt = state.shot.camera.optics
    lens_txt = f"{int(round(opt.focal_length_mm))}mm" if (opt and opt.focal_length_mm) else f"fov {state.shot.camera.fov_y_deg:.0f}d"
    slate = f"{state.shot.id} | f{state.frame:04d}/{max(0, total_frames - 1):04d} @ {fps_txt}fps | {lens_txt} | {scene.config.style}"
    draw.text((6, max(2, (slate_h - 11) // 2)), slate, fill=(238, 242, 248, 255))

    # Bottom burned-in dialogue subtitles
    if state.active_dialogue:
        line = state.active_dialogue[0]
        bar_h = max(20, min(32, h // 7))
        y0 = h - bar_h - 4
        draw.rectangle([(6, y0), (w - 6, h - 4)], fill=(16, 18, 24, 215), outline=(250, 184, 42, 240), width=1)
        dot_y = y0 + bar_h // 2
        draw.ellipse([(12, dot_y - 4), (20, dot_y + 4)], fill=(250, 184, 42, 255))
        caption = f'{line.speaker.upper()}: "{line.text}"'
        draw.text((26, y0 + max(3, (bar_h - 11) // 2)), caption, fill=(252, 250, 244, 255))

    return overlay.convert("RGB")


def render_frame_4d(
    scene: SceneIR,
    shot: Shot,
    width: int,
    height: int,
    frame_idx: int = 0,
    total_frames: int = 1,
    instance_color_fn: Any = None,
    bg_id: tuple[int, int, int] = (18, 18, 22),
    draw_slate: bool = True,
) -> dict[str, Image.Image]:
    """Render pixel-aligned id, depth, normal, and 3D/4D shaded preview passes for one frame."""
    state = resolve_frame_state(scene, shot, frame_idx)
    basis = camera_basis(state.shot.camera)
    xs = (np.arange(width) + 0.5) / width
    ys = (np.arange(height) + 0.5) / height
    ndc_x = (xs * 2.0 - 1.0) * basis.tan_x
    ndc_y = (1.0 - ys * 2.0) * basis.tan_y
    gx, gy = np.meshgrid(ndc_x, ndc_y)
    dirs = gx[..., None] * np.array(basis.right) + gy[..., None] * np.array(basis.up) + np.array(basis.forward)
    dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
    origin = np.array(basis.position, dtype=float)

    prims: list[Prim] = []
    part_id = 1
    for actor in scene.actors:
        ap, part_id = build_actor_prims(
            actor,
            state.actor_pos[actor.id],
            state.actor_facing[actor.id],
            state.hand_targets.get(actor.id),
            part_id,
        )
        prims.extend(ap)
    for hull in scene.hulls:
        pp, part_id = build_prop_prims(hull, state.prop_pos[hull.id], part_id)
        prims.extend(pp)

    best_t = np.full((height, width), np.inf)
    best_inst = np.full((height, width), -1, dtype=np.int32)
    best_part = np.full((height, width), -1, dtype=np.int32)
    best_n = np.zeros((height, width, 3), dtype=float)
    best_n[..., 2] = 1.0
    best_col = np.zeros((height, width, 3), dtype=float)

    inst_index: dict[str, int] = {}
    inst_names: list[str] = []
    for prim in prims:
        if prim.instance_id not in inst_index:
            inst_index[prim.instance_id] = len(inst_names)
            inst_names.append(prim.instance_id)
        iid = inst_index[prim.instance_id]
        if prim.kind == "sphere":
            hit, t, n = _hit_sphere(origin, dirs, prim.p0, prim.radius)
        elif prim.kind == "capsule":
            hit, t, n = _hit_capsule(origin, dirs, prim.p0, prim.p1, prim.radius)
        else:
            hit, t, n = _hit_box(origin, dirs, prim.lo, prim.hi)
        closer = hit & (t < best_t)
        if not np.any(closer):
            continue
        best_t = np.where(closer, t, best_t)
        best_inst = np.where(closer, iid, best_inst)
        best_part = np.where(closer, prim.part_id, best_part)
        best_n = np.where(closer[..., None], n, best_n)
        best_col = np.where(closer[..., None], np.array(prim.color_rgb, dtype=float), best_col)

    hit_any = best_inst >= 0

    # 1. ID pass
    ids = np.zeros((height, width, 3), dtype=np.uint8)
    ids[:] = bg_id
    for idx, name in enumerate(inst_names):
        col = instance_color_fn(name) if instance_color_fn else _studio_color(name)
        ids[best_inst == idx] = col

    # 2. Depth pass
    depth = np.zeros((height, width), dtype=np.uint8)
    if np.any(hit_any):
        lo_t = float(np.min(best_t[hit_any]))
        hi_t = max(float(np.max(best_t[hit_any])), lo_t + 1e-3)
        norm_d = np.clip((best_t - lo_t) / (hi_t - lo_t), 0.0, 1.0)
        depth = np.where(hit_any, np.round((1.0 - norm_d) * 235.0 + 20.0), 0).astype(np.uint8)

    # 3. Normal pass
    normals = np.zeros((height, width, 3), dtype=np.uint8)
    normals[:] = (128, 128, 255)
    if np.any(hit_any):
        enc = np.clip((best_n * 0.5 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
        normals = np.where(hit_any[..., None], enc, normals)

    # 4. 3D/4D Studio Shaded Preview (with art style + perspective floor + speaker ring + slate + subtitles)
    style = scene.config.style
    lt = scene.config.lighting
    bg_img = _render_background_and_floor(origin, dirs, scene, state, style)

    if np.any(hit_any):
        key_dir = _light_dir(lt.key_azimuth_deg, lt.key_elevation_deg)
        fill_dir = _light_dir(lt.key_azimuth_deg - 125.0, 25.0)
        rim_dir = _light_dir(lt.key_azimuth_deg + 165.0, 35.0)
        ndotl = np.clip(np.einsum("...i,i->...", best_n, key_dir), 0.0, 1.0)
        ndotf = np.clip(np.einsum("...i,i->...", best_n, fill_dir), 0.0, 1.0)
        view_dir = -dirs
        half_v = key_dir + view_dir
        half_v = half_v / np.maximum(np.linalg.norm(half_v, axis=-1, keepdims=True), 1e-9)
        spec = np.power(np.clip(np.einsum("...i,...i->...", best_n, half_v), 0.0, 1.0), 24.0) * 0.22
        rim = np.power(1.0 - np.clip(np.einsum("...i,...i->...", best_n, view_dir), 0.0, 1.0), 2.5) * lt.rim_ratio

        if style == "cel_outline":
            band = np.where(ndotl > 0.62, 1.0, np.where(ndotl > 0.22, 0.72, 0.44))
            shade = np.clip(lt.ambient + 0.78 * band + lt.fill_ratio * 0.35 * ndotf + rim * 0.6, 0.28, 1.15)
            lit = np.clip(best_col * shade[..., None] + spec[..., None] * 180.0, 0.0, 255.0)
        elif style == "storyboard_line":
            paper = np.array((248.0, 245.0, 236.0))
            tint = best_col * 0.22 + paper * 0.78
            band = np.where(ndotl > 0.25, 1.0, 0.88)
            lit = np.clip(tint * band[..., None], 0.0, 255.0)
        else:
            shade = np.clip(lt.ambient + 0.78 * ndotl + lt.fill_ratio * ndotf + rim, 0.15, 1.25)
            lit = np.clip(best_col * shade[..., None] + spec[..., None] * 220.0, 0.0, 255.0)

        preview_arr = np.where(hit_any[..., None], lit, bg_img)
    else:
        preview_arr = bg_img

    if style in {"cel_outline", "storyboard_line"}:
        preview_arr = _apply_ink_outlines(preview_arr, best_inst, best_part, best_t, best_n, hit_any)

    preview_img = Image.fromarray(np.clip(preview_arr, 0, 255).astype(np.uint8), mode="RGB")
    if draw_slate:
        preview_img = _draw_slate_and_subtitles(preview_img, scene, state, total_frames)

    return {
        "id": Image.fromarray(ids, mode="RGB"),
        "depth": Image.fromarray(depth, mode="L"),
        "normal": Image.fromarray(normals, mode="RGB"),
        "overlay": preview_img,
    }

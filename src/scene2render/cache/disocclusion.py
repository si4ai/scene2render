"""Separate disocclusion policy evaluation from baked world pixel caches."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from scene2render.errors import Scene2RenderError
from scene2render.ir.identifiers import check_output_tree

POLICY_LOCK_TO_CACHE = "lock_to_cache"
POLICY_PER_SHOT_SYNTH = "per_shot_synth"
POLICY_HYBRID_BUDGETED = "hybrid_budgeted"
DISOCCLUSION_POLICIES = (
    POLICY_LOCK_TO_CACHE,
    POLICY_PER_SHOT_SYNTH,
    POLICY_HYBRID_BUDGETED,
)


def _safe_cache_key(key: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in key).strip("._")
    if not cleaned:
        raise Scene2RenderError(f"invalid cache key: {key!r}")
    return cleaned


@dataclass
class WorldCacheEntry:
    """One baked reference pixel surface and its observed coverage mask."""

    key: str
    rgb: np.ndarray
    coverage_mask: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.rgb.shape[0]), int(self.rgb.shape[1])


class WorldCacheStore:
    """Baked pixel cache kept strictly separate from disocclusion policy decisions."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._entries: dict[str, WorldCacheEntry] = {}
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def put(
        self,
        key: str,
        rgb: np.ndarray,
        coverage_mask: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> WorldCacheEntry:
        safe_key = _safe_cache_key(key)
        rgb_arr = np.asarray(rgb, dtype=np.uint8)
        if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
            raise Scene2RenderError("world cache rgb must have shape (H, W, 3)")
        cov_arr = (np.asarray(coverage_mask) > 0).astype(np.uint8) * 255
        if cov_arr.shape != rgb_arr.shape[:2]:
            raise Scene2RenderError("world cache coverage_mask must match rgb height and width")
        entry = WorldCacheEntry(
            key=safe_key,
            rgb=rgb_arr.copy(),
            coverage_mask=cov_arr.copy(),
            metadata=dict(metadata or {}),
        )
        if self.cache_dir is not None:
            check_output_tree(self.cache_dir, allow_root_link=True)
        self._entries[safe_key] = entry
        if self.cache_dir is not None:
            Image.fromarray(entry.rgb, "RGB").save(self.cache_dir / f"{safe_key}.rgb.png")
            Image.fromarray(entry.coverage_mask, "L").save(self.cache_dir / f"{safe_key}.coverage.png")
            (self.cache_dir / f"{safe_key}.meta.json").write_text(
                json.dumps(entry.metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return entry

    def get(self, key: str) -> WorldCacheEntry | None:
        safe_key = _safe_cache_key(key)
        if safe_key in self._entries:
            return self._entries[safe_key]
        if self.cache_dir is not None:
            rgb_path = self.cache_dir / f"{safe_key}.rgb.png"
            cov_path = self.cache_dir / f"{safe_key}.coverage.png"
            meta_path = self.cache_dir / f"{safe_key}.meta.json"
            if rgb_path.is_file() and cov_path.is_file():
                with Image.open(rgb_path) as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                with Image.open(cov_path) as im:
                    cov = np.asarray(im.convert("L"), dtype=np.uint8)
                meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
                entry = WorldCacheEntry(key=safe_key, rgb=rgb, coverage_mask=cov, metadata=meta)
                self._entries[safe_key] = entry
                return entry
        return None

    def has(self, key: str) -> bool:
        return self.get(key) is not None

    def keys(self) -> list[str]:
        found = set(self._entries.keys())
        if self.cache_dir is not None and self.cache_dir.is_dir():
            for path in self.cache_dir.glob("*.rgb.png"):
                found.add(path.name[: -len(".rgb.png")])
        return sorted(found)

    def clear(self) -> None:
        self._entries.clear()


@dataclass(frozen=True)
class DisocclusionDecision:
    policy: str
    action: str
    unobserved_pixels: int
    total_pixels: int
    unobserved_fraction: float
    budget_fraction: float | None
    budget_exceeded: bool
    cache_hit: bool
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "action": self.action,
            "unobserved_pixels": self.unobserved_pixels,
            "total_pixels": self.total_pixels,
            "unobserved_fraction": round(float(self.unobserved_fraction), 6),
            "budget_fraction": None if self.budget_fraction is None else round(float(self.budget_fraction), 6),
            "budget_exceeded": self.budget_exceeded,
            "cache_hit": self.cache_hit,
            "note": self.note,
        }


def hatch_unknown_zones(
    image: np.ndarray,
    unknown_mask: np.ndarray,
    *,
    stripe_rgb: tuple[int, int, int] = (255, 196, 0),
    bg_rgb: tuple[int, int, int] = (36, 36, 44),
    spacing: int = 8,
    thickness: int = 2,
) -> np.ndarray:
    """Overlay crisp diagonal hatching across unobserved pixels without mutating known pixels."""
    if spacing < 2:
        raise Scene2RenderError("hatch spacing must be >= 2")
    if thickness < 1 or thickness >= spacing:
        raise Scene2RenderError("hatch thickness must be between 1 and spacing - 1")
    out = np.asarray(image, dtype=np.uint8).copy()
    if out.ndim != 3 or out.shape[2] != 3:
        raise Scene2RenderError("image must have shape (H, W, 3)")
    mask = np.asarray(unknown_mask) > 0
    if mask.shape != out.shape[:2]:
        raise Scene2RenderError("unknown_mask must match image height and width")
    if not np.any(mask):
        return out
    h, w = out.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.int32)
    stripes = ((yy + xx) % int(spacing)) < int(thickness)
    out[mask & stripes] = np.array(stripe_rgb, dtype=np.uint8)
    out[mask & ~stripes] = np.array(bg_rgb, dtype=np.uint8)
    return out


class DisocclusionPolicyEngine:
    """Evaluates unobserved pixel zones against a policy independent of pixel cache storage."""

    def __init__(self, default_budget_fraction: float = 0.15) -> None:
        if not (0.0 <= default_budget_fraction <= 1.0):
            raise Scene2RenderError("default_budget_fraction must be between 0.0 and 1.0")
        self.default_budget_fraction = float(default_budget_fraction)

    def evaluate(
        self,
        policy: str,
        unknown_mask: np.ndarray,
        *,
        cache_hit: bool = False,
        budget_fraction: float | None = None,
    ) -> DisocclusionDecision:
        if policy not in DISOCCLUSION_POLICIES:
            raise Scene2RenderError(
                f"unknown disocclusion policy: {policy!r} (choose {', '.join(DISOCCLUSION_POLICIES)})"
            )
        mask = np.asarray(unknown_mask) > 0
        total = int(mask.size)
        unobserved = int(mask.sum())
        fraction = float(unobserved) / float(total) if total > 0 else 0.0

        if policy == POLICY_LOCK_TO_CACHE:
            note = "locked to baked world cache; unobserved pixels remain hatched as unknown"
            return DisocclusionDecision(
                policy=policy,
                action="reuse_cache",
                unobserved_pixels=unobserved,
                total_pixels=total,
                unobserved_fraction=fraction,
                budget_fraction=None,
                budget_exceeded=False,
                cache_hit=bool(cache_hit),
                note=note,
            )

        if policy == POLICY_PER_SHOT_SYNTH:
            note = "synthesizing unobserved regions per shot without locking to baked cache"
            return DisocclusionDecision(
                policy=policy,
                action="synthesize_shot",
                unobserved_pixels=unobserved,
                total_pixels=total,
                unobserved_fraction=fraction,
                budget_fraction=None,
                budget_exceeded=False,
                cache_hit=bool(cache_hit),
                note=note,
            )

        budget = self.default_budget_fraction if budget_fraction is None else float(budget_fraction)
        if not (0.0 <= budget <= 1.0):
            raise Scene2RenderError("budget_fraction must be between 0.0 and 1.0")
        exceeded = fraction > budget
        if exceeded:
            return DisocclusionDecision(
                policy=policy,
                action="budget_exceeded_synth",
                unobserved_pixels=unobserved,
                total_pixels=total,
                unobserved_fraction=fraction,
                budget_fraction=budget,
                budget_exceeded=True,
                cache_hit=bool(cache_hit),
                note=f"unobserved fraction {fraction:.4f} exceeds budget {budget:.4f}; falling back to per-shot synth",
            )
        return DisocclusionDecision(
            policy=policy,
            action="hybrid_inpaint",
            unobserved_pixels=unobserved,
            total_pixels=total,
            unobserved_fraction=fraction,
            budget_fraction=budget,
            budget_exceeded=False,
            cache_hit=bool(cache_hit),
            note=f"unobserved fraction {fraction:.4f} within budget {budget:.4f}; hybrid cache + targeted inpaint",
        )

    def apply_to_image(
        self,
        image: np.ndarray,
        unknown_mask: np.ndarray,
        policy: str,
        *,
        cache_entry: WorldCacheEntry | None = None,
        budget_fraction: float | None = None,
    ) -> tuple[np.ndarray, DisocclusionDecision]:
        decision = self.evaluate(
            policy,
            unknown_mask,
            cache_hit=cache_entry is not None,
            budget_fraction=budget_fraction,
        )
        hatched = hatch_unknown_zones(image, unknown_mask)
        return hatched, decision

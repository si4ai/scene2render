"""Baked world cache store and disocclusion policy engine."""

from scene2render.cache.disocclusion import (
    DISOCCLUSION_POLICIES,
    POLICY_HYBRID_BUDGETED,
    POLICY_LOCK_TO_CACHE,
    POLICY_PER_SHOT_SYNTH,
    DisocclusionDecision,
    DisocclusionPolicyEngine,
    WorldCacheEntry,
    WorldCacheStore,
    hatch_unknown_zones,
)

__all__ = [
    "DISOCCLUSION_POLICIES",
    "POLICY_HYBRID_BUDGETED",
    "POLICY_LOCK_TO_CACHE",
    "POLICY_PER_SHOT_SYNTH",
    "DisocclusionDecision",
    "DisocclusionPolicyEngine",
    "WorldCacheEntry",
    "WorldCacheStore",
    "hatch_unknown_zones",
]

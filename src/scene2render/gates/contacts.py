"""contacts: floor penetration, floating actors, and hull overlap."""

from __future__ import annotations

from scene2render.gates.engine import GateFinding
from scene2render.interfaces import ContinuityGate
from scene2render.ir.models import Hull, SceneIR

DEFAULT_CONTACT_TOLERANCE_M = 0.02
# Overlap counts as excessive when the XZ penetration is deeper than this
# fraction of the smaller footprint's width.
DEFAULT_OVERLAP_FRACTION = 0.5
HELD_KINDS = ("hold", "hand_off")
SCENE_SCOPE = "*"


def _tolerance(scene: SceneIR) -> float:
    tol = getattr(scene.config.tolerances, "contact_tolerance_m", None)
    return DEFAULT_CONTACT_TOLERANCE_M if tol is None else float(tol)


def _overlap_fraction(scene: SceneIR) -> float:
    frac = getattr(scene.config.tolerances, "contact_overlap_fraction", None)
    return DEFAULT_OVERLAP_FRACTION if frac is None else float(frac)


def _xz_penetration(a: Hull, b: Hull) -> tuple[float, float]:
    """(penetration depth in XZ, smaller footprint width)."""
    alo, ahi = a.bounds()
    blo, bhi = b.bounds()
    ox = min(ahi[0], bhi[0]) - max(alo[0], blo[0])
    oz = min(ahi[2], bhi[2]) - max(alo[2], blo[2])
    oy = min(ahi[1], bhi[1]) - max(alo[1], blo[1])
    if ox <= 0 or oz <= 0 or oy <= 0:
        return 0.0, 1.0
    smaller = min(ahi[0] - alo[0], ahi[2] - alo[2], bhi[0] - blo[0], bhi[2] - blo[2])
    return min(ox, oz), max(smaller, 1e-9)


class ContactsGate(ContinuityGate):
    """checks that actors and props rest on the floor without sinking, that
    actors are supported, and that hulls do not pass through each other.

    - floor_penetration: any actor or prop whose lowest point is below
      -tolerance.
    - floating_actor: an actor whose lowest point is above +tolerance.
      Props may rest on other props, so they are not checked for floating.
    - hull_overlap: two actors, or an actor and a prop, whose bounds overlap
      in every axis with an XZ penetration deeper than the overlap fraction
      times the smaller footprint. A prop named by a hold or hand_off
      interaction is skipped against actors, since it is meant to be held.

    Findings are errors unless scene.severity_overrides sets the gate to
    warn or allow_override. Tolerances come from config.tolerances
    (contact_tolerance_m, contact_overlap_fraction) when present.
    """

    name = "contacts"

    def check(self, scene: SceneIR) -> list[GateFinding]:
        findings: list[GateFinding] = []
        tol = _tolerance(scene)
        frac = _overlap_fraction(scene)
        actor_ids = {a.id for a in scene.actors}

        for hull in scene.all_hulls():
            lo, _ = hull.bounds()
            if lo[1] < -tol:
                findings.append(
                    GateFinding(
                        self.name,
                        SCENE_SCOPE,
                        "floor_penetration",
                        f"{hull.id} sinks {-lo[1]:.3f} m below the floor (tolerance {tol:.3f} m)",
                    )
                )
            elif hull.id in actor_ids and lo[1] > tol:
                findings.append(
                    GateFinding(
                        self.name,
                        SCENE_SCOPE,
                        "floating_actor",
                        f"actor {hull.id} floats {lo[1]:.3f} m above the floor (tolerance {tol:.3f} m)",
                    )
                )

        held = {it.prop_id for it in scene.all_interactions() if it.kind in HELD_KINDS}
        hulls = sorted(scene.all_hulls(), key=lambda h: h.id)
        for i, a in enumerate(hulls):
            for b in hulls[i + 1 :]:
                a_actor = a.id in actor_ids
                b_actor = b.id in actor_ids
                if not a_actor and not b_actor:
                    continue
                if (a_actor != b_actor) and ((b.id if a_actor else a.id) in held):
                    continue
                depth, smaller = _xz_penetration(a, b)
                if depth > frac * smaller and depth > tol:
                    findings.append(
                        GateFinding(
                            self.name,
                            SCENE_SCOPE,
                            "hull_overlap",
                            f"{a.id} and {b.id} overlap by {depth:.3f} m in plan",
                        )
                    )
        return findings

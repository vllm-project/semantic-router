"""Shared ConfigSpace context builder for search proposers.

Numeric/structural search lives in ``d3_stage_bo`` (single entry). This module
only builds the ``SpaceContext`` that domains need.
"""

from __future__ import annotations

from collections.abc import Sequence

from recipe_lab.rsi.configspace import SpaceContext
from recipe_lab.rsi.models import IntentSpec, InventorySnapshot, ResolvedGoal
from recipe_lab.rsi.ports import EvidencePort


def build_context(
    inventory: InventorySnapshot,
    intent: IntentSpec,
    evidence: EvidencePort | None,
    goal: ResolvedGoal,
    *,
    domain_labels: Sequence[str] = (),
) -> SpaceContext:
    eligible = inventory.eligible(intent.redlines.never_route)
    topology = (
        intent.long_loop.topology_enabled or "topology" in intent.long_loop.proposers
    )
    labels = list(domain_labels)
    if not labels and topology and evidence is not None:
        bundle = evidence.query("latest", goal)
        labels = sorted({str(i["domain"]) for i in bundle.items if i.get("domain")})
    stats: dict[str, dict[str, tuple[float, float]]] = {}
    if evidence is not None:
        agg: dict[tuple[str, str], list[float]] = {}
        for it in evidence.query("latest", goal).items:
            if "model" not in it or "correct" not in it:
                continue
            for dom in (str(it.get("domain") or "*"), "*"):
                a = agg.setdefault((dom, str(it["model"])), [0.0, 0.0, 0.0])
                a[0] += float(it["correct"])
                a[1] += float(it.get("cost", 0.0))
                a[2] += 1.0
        for (dom, m), (q, c, n) in agg.items():
            if n >= 8:
                stats.setdefault(dom, {})[m] = (q / n, c / n)
    return SpaceContext(
        stats=stats,
        models=eligible,
        cost_order=inventory.cost_order or eligible,
        domain_labels=labels,
        never_route=frozenset(intent.redlines.never_route),
        allow_topology=topology,
    )

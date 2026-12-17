"""ConfigSpace: composes config domains into one searchable space.

Each domain is a self-contained plugin:

    name: str
    requires: tuple[str, ...]            capabilities a backend must offer
    params(doc, ctx) -> list[Param]      continuous / discrete knobs
    mutate(doc, ctx, rng) -> doc | None  optional structural move (in place on a copy)

Domains never import each other. The space filters them by (a) the intent's
enabled domains and (b) the capabilities the replay backend declares, so
unsupported knobs are never searched on evidence that cannot score them.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from recipe_lab.rsi.configspace.params import Param

ALL_CAPABILITIES = frozenset({"single_turn", "session", "online", "multimodal"})


@dataclass
class SpaceContext:
    """Facts domains may need that are not in the document."""

    models: Sequence[str] = ()
    cost_order: Sequence[str] = ()
    domain_labels: Sequence[str] = ()
    complexity_labels: Sequence[str] = ("easy", "medium", "hard")
    never_route: frozenset[str] = frozenset()
    allow_topology: bool = False
    # domain -> model -> (quality, cost) measured on the evidence bank; "*" = all.
    stats: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


def pick_guided(
    ctx: SpaceContext, domain: str | None, rng: random.Random
) -> str | None:
    """Cheapest model within a random quality slack of the best, from evidence stats."""
    table = ctx.stats.get(domain or "*") or ctx.stats.get("*")
    if not table:
        return None
    ok = {
        m: qc
        for m, qc in table.items()
        if m not in ctx.never_route and (not ctx.models or m in ctx.models)
    }
    if not ok:
        return None
    best = max(q for q, _ in ok.values())
    slack = rng.choice([0.0, 0.03, 0.06, 0.1])
    return min(
        (m for m, (q, _) in ok.items() if q >= best - slack), key=lambda m: ok[m][1]
    )


class ConfigDomain(Protocol):
    name: str
    requires: tuple[str, ...]

    def params(self, doc: dict[str, Any], ctx: SpaceContext) -> list[Param]: ...

    # Optional: ``mutate(doc, ctx, rng) -> bool`` for structural moves.


class ConfigSpace:
    def __init__(
        self,
        domains: Iterable[ConfigDomain],
        *,
        enabled: Iterable[str] | None = None,
        capabilities: Iterable[str] = ALL_CAPABILITIES,
    ) -> None:
        caps = frozenset(capabilities)
        on = None if enabled is None else set(enabled)
        self.domains = [
            d
            for d in domains
            if (on is None or d.name in on) and set(d.requires) <= caps
        ]

    def names(self) -> list[str]:
        return [d.name for d in self.domains]

    def params(self, doc: dict[str, Any], ctx: SpaceContext) -> list[Param]:
        out: list[Param] = []
        for d in self.domains:
            out.extend(d.params(doc, ctx))
        return out

    def mutate(
        self, doc: dict[str, Any], ctx: SpaceContext, rng: random.Random
    ) -> tuple[dict[str, Any], str] | None:
        """One random edit: a parameter perturbation or a structural move."""
        params = self.params(doc, ctx)
        movers = [d for d in self.domains if hasattr(d, "mutate")]
        w_param = 2.0 if params else 0.0
        options = (["param"] if w_param > 0 else []) + [d.name for d in movers]
        weights = ([w_param] if w_param > 0 else []) + [1.0] * len(movers)
        if not options:
            return None
        choice = rng.choices(options, weights)[0]
        out = copy.deepcopy(doc)
        if choice == "param":
            p = rng.choice(params)
            cur = p.read(out)
            new = p.perturb(cur, rng)
            if new == cur:
                return None
            from recipe_lab.rsi.docpath import set_path

            set_path(out, p.path, new)
            return out, f"param:{p.domain}"
        dom = next(d for d in movers if d.name == choice)
        return (out, f"mutate:{dom.name}") if dom.mutate(out, ctx, rng) else None


def default_space(
    *,
    enabled: Iterable[str] | None = None,
    capabilities: Iterable[str] = ("single_turn",),
) -> ConfigSpace:
    from recipe_lab.rsi.configspace.domains.algorithm import AlgorithmDomain
    from recipe_lab.rsi.configspace.domains.generic import GenericKnobs
    from recipe_lab.rsi.configspace.domains.learning import Learning, Protection
    from recipe_lab.rsi.configspace.domains.modelsets import ModelSets
    from recipe_lab.rsi.configspace.domains.plugins import Plugins
    from recipe_lab.rsi.configspace.domains.rules import Rules
    from recipe_lab.rsi.configspace.domains.scores import ModelScores
    from recipe_lab.rsi.configspace.domains.thresholds import SignalThresholds

    return ConfigSpace(
        [
            SignalThresholds(),
            ModelScores(),
            AlgorithmDomain(),
            ModelSets(),
            Rules(),
            Learning(),
            Protection(),
            Plugins(),
            GenericKnobs(),
        ],
        enabled=enabled,
        capabilities=capabilities,
    )

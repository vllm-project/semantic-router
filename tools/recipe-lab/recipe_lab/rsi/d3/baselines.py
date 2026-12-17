"""Budget-matched controls for the ablation, and the evaluation counter."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

from recipe_lab.rsi.evolve.candidates import build_candidate
from recipe_lab.rsi.evolve.objective import make_objective, summarize
from recipe_lab.rsi.evolve.space_proposers import build_context
from recipe_lab.rsi.models import (
    Candidate,
    Finding,
    IntentSpec,
    InventorySnapshot,
    ResolvedGoal,
    Version,
    _stable_digest,
)


class CountingBackend:
    """Counts distinct calibration evaluations a proposer asks for."""

    def __init__(self, inner: Any) -> None:
        self._b = inner
        self.count = 0
        self._seen: set[tuple] = set()

    def run(self, document, split, *, epoch: int = 0):
        if split == "calib":
            k = (
                getattr(self._b, "window", 0),
                getattr(self._b, "_version", 0),
                _stable_digest(document),
            )
            if k not in self._seen:
                self._seen.add(k)
                self.count += 1
        return self._b.run(document, split, epoch=epoch)

    def __getattr__(self, name: str):
        return getattr(self._b, name)


class RandomSpaceProposer:
    """Random-search control: independent random ConfigSpace edits, best kept."""

    name = "random_space"
    ungated = True

    def __init__(
        self,
        backend: Any,
        space: Any,
        evidence: Any,
        *,
        domain_labels: Sequence[str] = (),
        budget: int = 64,
        top_k: int = 3,
        rng: random.Random | None = None,
    ) -> None:
        self.backend, self.space, self.evidence = backend, space, evidence
        self.domain_labels, self.budget, self.top_k = domain_labels, budget, top_k
        self.rng = rng or random.Random(0)

    def propose(
        self,
        findings: Sequence[Finding],
        version: Version,
        goal: ResolvedGoal,
        inventory: InventorySnapshot,
        intent: IntentSpec,
    ) -> list[Candidate]:
        ctx = build_context(
            inventory, intent, self.evidence, goal, domain_labels=self.domain_labels
        )
        ref = summarize(self.backend.run(version.document, "calib"))
        objective = make_objective(goal, ref)
        base = objective(ref)
        found: dict[str, tuple[float, dict]] = {}
        for _ in range(self.budget):
            doc = version.document
            for _ in range(self.rng.randint(1, 3)):
                r = self.space.mutate(doc, ctx, self.rng)
                if r is not None:
                    doc = r[0]
            if doc is version.document:
                continue
            s = objective(summarize(self.backend.run(doc, "calib")))
            if s > base + 1e-9:
                found[_stable_digest(doc)] = (s, doc)
        out: list[Candidate] = []
        for s, doc in sorted(found.values(), key=lambda t: -t[0])[: self.top_k]:
            c = build_candidate(
                self.name,
                version,
                doc,
                f"random search: calib objective {base:+.4f} -> {s:+.4f}",
                findings,
            )
            if c is not None:
                out.append(c)
        return out

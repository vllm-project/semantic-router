"""Replay backend, evidence plane, inventory and frozen-test truth over a SimWorld."""

from __future__ import annotations

import json
import random
from typing import Any

from recipe_lab.rsi.evolve.objective import summarize
from recipe_lab.rsi.models import (
    CaseResult,
    EvidenceBundle,
    InventorySnapshot,
    IntentSpec,
    ResolvedGoal,
)
from recipe_lab.rsi.sim.world import Case, SimWorld, compile_document, route


def _key(doc: dict[str, Any]) -> str:
    recipes = doc.get("recipes") or [{}]
    return json.dumps(recipes[0].get("decisions") or [], sort_keys=True, default=str)


class SimReplayBackend:
    """Implements ReplayBackendPort. calib/dev refresh each window; live per epoch."""

    def __init__(
        self,
        world: SimWorld,
        *,
        seed: int,
        n_calib: int = 600,
        n_dev: int = 1500,
        n_live: int = 1200,
        n_frozen: int = 4000,
    ) -> None:
        self.world = world
        self.seed = seed
        self.n = {"calib": n_calib, "dev": n_dev, "live": n_live}
        self.window = 0
        self._cases: dict[tuple, list[Case]] = {}
        self._cache: dict[tuple, list[CaseResult]] = {}
        self._frozen = world.sample_cases(
            random.Random(f"{seed}-frozen"), n_frozen, "frozen"
        )

    def advance_window(self) -> None:
        self.window += 1

    def cases(self, split: str, epoch: int = 0) -> list[Case]:
        tag = epoch if split == "live" else self.window
        k = (split, tag)
        if k not in self._cases:
            rng = random.Random(f"{self.seed}-{split}-{tag}")
            self._cases[k] = self.world.sample_cases(
                rng, self.n[split], f"{split}{tag}"
            )
        return self._cases[k]

    def _replay(self, doc: dict[str, Any], cases: list[Case]) -> list[CaseResult]:
        compiled = compile_document(doc, self.world)
        out = []
        for c in cases:
            r = route(compiled, self.world, c)
            if r is None:
                out.append(CaseResult(c.case_id, 0.0, 0.0, 0.0, "", c.domain))
                continue
            dec, m = r
            out.append(
                CaseResult(
                    c.case_id,
                    1.0 if self.world.correct(m, c) else 0.0,
                    self.world.cost(m, c),
                    self.world.latency(m, c),
                    m,
                    c.domain,
                )
            )
        return out

    def run(
        self, document: dict[str, Any], split: str, *, epoch: int = 0
    ) -> list[CaseResult]:
        tag = epoch if split == "live" else self.window
        ck = (self.world.version, split, tag, _key(document))
        if ck not in self._cache:
            self._cache[ck] = self._replay(document, self.cases(split, epoch))
        return self._cache[ck]

    # ---- harness-only access (never wired into the control plane) ----
    def truth(self, document: dict[str, Any]) -> dict[str, float]:
        return summarize(self._replay(document, self._frozen))

    def evidence_items(
        self, document: dict[str, Any], split: str = "calib"
    ) -> list[dict[str, Any]]:
        compiled = compile_document(document, self.world)
        items: list[dict[str, Any]] = []
        for c in self.cases(split):
            r = route(compiled, self.world, c)
            dec, served = r if r else ("default", "")
            rows = []
            for m in self.world.models:
                rows.append(
                    {
                        "case_id": c.case_id,
                        "decision": dec,
                        "domain": c.domain,
                        "model": m.name,
                        "correct": self.world.correct(m.name, c),
                        "cost": self.world.cost(m.name, c),
                        "served": m.name == served,
                    }
                )
            sv = next((x for x in rows if x["served"]), None)
            if sv is not None:
                cheaper_ok = any(
                    x["correct"] and x["cost"] < sv["cost"] for x in rows if x is not sv
                )
                any_ok = any(x["correct"] for x in rows if x is not sv)
                sv["outcome"] = (
                    ("overprovisioned" if cheaper_ok else "good_fit")
                    if sv["correct"]
                    else ("underpowered" if any_ok else "unwinnable")
                )
            items.extend(rows)
        return items


class SimEvidence:
    """EvidencePort: full-information bank over the current calib window."""

    def __init__(self, backend: SimReplayBackend, active_doc) -> None:
        self.backend = backend
        self.active_doc = active_doc

    def query(self, window: str, goal: ResolvedGoal) -> EvidenceBundle:
        doc = self.active_doc()
        return EvidenceBundle(
            window=window,
            items=self.backend.evidence_items(doc, "calib") if doc else [],
        )


class SimInventory:
    def __init__(self, world: SimWorld) -> None:
        self.world = world

    def snapshot(self, intent: IntentSpec) -> InventorySnapshot:
        ordered = sorted(self.world.models, key=lambda m: m.cost)
        names = [m.name for m in ordered]
        return InventorySnapshot(models=names, cost_order=names)

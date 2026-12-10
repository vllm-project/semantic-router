"""Proposers that search a ConfigSpace (domain-agnostic).

They know Params and ConfigSpace only; what a knob means lives in the
configspace domains, what a case is lives in the replay backend.
"""

from __future__ import annotations

import random
from typing import Sequence

from recipe_lab.rsi.configspace import ConfigSpace, SpaceContext
from recipe_lab.rsi.evolve.bayesopt import BayesOpt1D
from recipe_lab.rsi.evolve.candidates import build_candidate
from recipe_lab.rsi.evolve.engine import EvolutionEngine
from recipe_lab.rsi.evolve.objective import make_objective, summarize
from recipe_lab.rsi.models import (
    Candidate,
    Finding,
    IntentSpec,
    InventorySnapshot,
    ResolvedGoal,
    Version,
    _stable_digest,
)
from recipe_lab.rsi.ports import EvidencePort, ReplayBackendPort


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


class SpaceBOProposer:
    """Coordinate-wise GP/EI over every numeric Param; enums by exhaustive try."""

    name = "space_bo"

    def __init__(
        self,
        backend: ReplayBackendPort,
        space: ConfigSpace,
        evidence: EvidencePort | None = None,
        *,
        domain_labels: Sequence[str] = (),
        rng: random.Random | None = None,
        n_init: int = 3,
        n_iter: int = 5,
        min_gain: float = 1e-4,
        max_params: int = 24,
    ) -> None:
        self.backend, self.space, self.evidence = backend, space, evidence
        self.domain_labels = domain_labels
        self.rng = rng or random.Random(0)
        self.n_init, self.n_iter = n_init, n_iter
        self.min_gain, self.max_params = min_gain, max_params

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
        params = self.space.params(version.document, ctx)
        if not params:
            return []
        if len(params) > self.max_params:
            params = self.rng.sample(params, self.max_params)
        ref = summarize(self.backend.run(version.document, "calib"))
        objective = make_objective(goal, ref)

        def score(doc: dict) -> float:
            return objective(summarize(self.backend.run(doc, "calib")))

        doc = version.document
        base = cur_score = score(doc)
        moved: list[str] = []
        for p in params:
            cur = p.read(doc)
            if p.kind in ("float", "int"):
                bo = BayesOpt1D(
                    float(p.lo),
                    float(p.hi),
                    rng=self.rng,
                    n_init=self.n_init,
                    n_iter=self.n_iter,
                )
                res = bo.optimize(
                    lambda x, p=p: score(p.with_value(doc, p.clamp(x))),
                    seeds=[float(cur)],
                )
                best_v, best_y = p.clamp(res.best_x), res.best_y
            else:
                options = p.choices or (True, False)
                scored = [(score(p.with_value(doc, c)), c) for c in options if c != cur]
                if not scored:
                    continue
                best_y, best_v = max(scored, key=lambda t: t[0])
            if best_y > cur_score + self.min_gain and best_v != cur:
                doc = p.with_value(doc, best_v)
                cur_score = score(doc)
                moved.append(f"{p.path.split('.', 1)[-1]}={best_v}")
        if not moved:
            return []
        cand = build_candidate(
            self.name,
            version,
            doc,
            f"space-bo {len(moved)} knobs: "
            + ", ".join(moved[:6])
            + f" (calib objective {base:+.4f} -> {cur_score:+.4f})",
            findings,
        )
        return [cand] if cand else []


class SpaceEvolveProposer:
    """(mu+lambda) Pareto evolution whose operators come from the ConfigSpace."""

    name = "space_evolve"

    def __init__(
        self,
        backend: ReplayBackendPort,
        space: ConfigSpace,
        evidence: EvidencePort | None = None,
        *,
        domain_labels: Sequence[str] = (),
        rng: random.Random | None = None,
        pop_size: int = 16,
        offspring: int = 24,
        generations: int = 24,
        top_k: int = 3,
        max_evaluations: int = 1200,
    ) -> None:
        self.backend, self.space, self.evidence = backend, space, evidence
        self.domain_labels = domain_labels
        self.rng = rng or random.Random(0)
        self.pop_size, self.offspring = pop_size, offspring
        self.generations, self.top_k = generations, top_k
        self.max_evaluations = max_evaluations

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
        floor = ref["quality"] - goal.non_inferior_delta
        cache: dict[str, float] = {}

        def evaluate(doc: dict):
            m = summarize(self.backend.run(doc, "calib"))
            cache[_stable_digest(doc)] = objective(m)
            return (m["quality"], -m["cost"]), m["quality"] >= floor

        engine = EvolutionEngine(
            mutate=lambda d, rng: self.space.mutate(d, ctx, rng),
            evaluate=evaluate,
            key=_stable_digest,
            rng=self.rng,
            pop_size=self.pop_size,
            offspring=self.offspring,
            generations=self.generations,
            max_evaluations=self.max_evaluations,
        )
        result = engine.run([version.document])
        parent_key = _stable_digest(version.document)
        parent_score = cache.get(parent_key, objective(ref))
        ranked = sorted(
            (s for s in result.archive.values() if s.feasible and s.key != parent_key),
            key=lambda s: -cache[s.key],
        )
        out: list[Candidate] = []
        for s in ranked:
            if cache[s.key] <= parent_score + 1e-9:
                break
            cand = build_candidate(
                self.name,
                version,
                s.genome,
                f"space-evolve gen{s.generation} via {s.origin}: calib objective "
                f"{parent_score:+.4f} -> {cache[s.key]:+.4f} ({result.evaluations} evals)",
                findings,
            )
            if cand is not None:
                out.append(cand)
            if len(out) >= self.top_k:
                break
        return out

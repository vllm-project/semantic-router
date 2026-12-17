"""Evolutionary proposer: Pareto search over recipe structure and parameters."""

from __future__ import annotations

import random
from collections.abc import Sequence

from recipe_lab.rsi.evolve.candidates import build_candidate
from recipe_lab.rsi.evolve.engine import EvolutionEngine
from recipe_lab.rsi.evolve.objective import make_objective, summarize
from recipe_lab.rsi.evolve.operators import RecipeOperators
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


class EvolutionaryRecipeProposer:
    """(mu+lambda) Pareto evolution over (quality up, cost down) on the calib split.

    Topology operators (split/merge by domain) are enabled only when the intent
    unlocks topology; domains come from the evidence, never from the operator.
    """

    name = "evolve"

    def __init__(
        self,
        backend: ReplayBackendPort,
        evidence: EvidencePort,
        *,
        rng: random.Random | None = None,
        pop_size: int = 10,
        offspring: int = 12,
        generations: int = 8,
        top_k: int = 3,
        max_evaluations: int = 200,
    ) -> None:
        self.backend = backend
        self.evidence = evidence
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
        eligible = inventory.eligible(intent.redlines.never_route)
        topology = (
            intent.long_loop.topology_enabled
            or "topology" in intent.long_loop.proposers
        )
        domains: list[str] = []
        if topology:
            bundle = self.evidence.query("latest", goal)
            domains = sorted(
                {str(i["domain"]) for i in bundle.items if i.get("domain")}
            )
        ops = RecipeOperators(
            models=eligible,
            cost_order=inventory.cost_order or eligible,
            domains=domains,
            allow_topology=topology,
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
            mutate=ops.mutate,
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
                f"evolve gen{s.generation} via {s.origin}: calib objective "
                f"{parent_score:+.4f} -> {cache[s.key]:+.4f} "
                f"({result.evaluations} evals)",
                findings,
            )
            if cand is not None:
                out.append(cand)
            if len(out) >= self.top_k:
                break
        return out

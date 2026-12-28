"""Generic multi-objective evolutionary search (NSGA-II style selection).

Pure: knows nothing about recipes. A genome is any value with a stable string
key; ``mutate`` and ``evaluate`` are injected.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Generic, TypeVar

G = TypeVar("G")


@dataclass
class Scored(Generic[G]):
    genome: G
    key: str
    objectives: tuple[float, ...]  # all maximized
    feasible: bool = True
    generation: int = 0
    rank: int = 0
    crowding: float = 0.0
    origin: str = ""


def dominates(a: Scored, b: Scored) -> bool:
    if a.feasible != b.feasible:
        return a.feasible
    ge = all(x >= y for x, y in zip(a.objectives, b.objectives))
    gt = any(x > y for x, y in zip(a.objectives, b.objectives))
    return ge and gt


def non_dominated_sort(pop: Sequence[Scored]) -> list[list[Scored]]:
    fronts: list[list[Scored]] = []
    dominated_by: dict[str, list[Scored]] = {s.key: [] for s in pop}
    counts: dict[str, int] = {s.key: 0 for s in pop}
    first: list[Scored] = []
    for p in pop:
        for q in pop:
            if p is q:
                continue
            if dominates(p, q):
                dominated_by[p.key].append(q)
            elif dominates(q, p):
                counts[p.key] += 1
        if counts[p.key] == 0:
            p.rank = 0
            first.append(p)
    cur = first
    while cur:
        fronts.append(cur)
        nxt: list[Scored] = []
        for p in cur:
            for q in dominated_by[p.key]:
                counts[q.key] -= 1
                if counts[q.key] == 0:
                    q.rank = len(fronts)
                    nxt.append(q)
        cur = nxt
    return fronts


def assign_crowding(front: Sequence[Scored]) -> None:
    for s in front:
        s.crowding = 0.0
    if len(front) <= 2:
        for s in front:
            s.crowding = float("inf")
        return
    m = len(front[0].objectives)
    for i in range(m):
        ordered = sorted(front, key=lambda s: s.objectives[i])
        ordered[0].crowding = ordered[-1].crowding = float("inf")
        span = ordered[-1].objectives[i] - ordered[0].objectives[i]
        if span <= 0:
            continue
        for j in range(1, len(ordered) - 1):
            ordered[j].crowding += (
                ordered[j + 1].objectives[i] - ordered[j - 1].objectives[i]
            ) / span


@dataclass
class EvolutionResult(Generic[G]):
    front: list[Scored[G]]
    archive: dict[str, Scored[G]]
    evaluations: int
    history: list[dict] = field(default_factory=list)


class EvolutionEngine(Generic[G]):
    """(mu + lambda) evolution with an archive and Pareto survivor selection."""

    def __init__(
        self,
        *,
        mutate: Callable[[G, random.Random], tuple[G, str] | None],
        evaluate: Callable[[G], tuple[tuple[float, ...], bool]],
        key: Callable[[G], str],
        rng: random.Random,
        pop_size: int = 8,
        offspring: int = 8,
        generations: int = 4,
        max_evaluations: int | None = None,
    ) -> None:
        self.mutate = mutate
        self.evaluate = evaluate
        self.key = key
        self.rng = rng
        self.pop_size = pop_size
        self.offspring = offspring
        self.generations = generations
        self.max_evaluations = max_evaluations

    def _score(
        self, genome: G, gen: int, origin: str, archive: dict[str, Scored]
    ) -> Scored | None:
        k = self.key(genome)
        if k in archive:
            return None
        obj, feas = self.evaluate(genome)
        s = Scored(
            genome=genome,
            key=k,
            objectives=obj,
            feasible=feas,
            generation=gen,
            origin=origin,
        )
        archive[k] = s
        return s

    def _select(self, pool: Sequence[Scored]) -> list[Scored]:
        fronts = non_dominated_sort(pool)
        out: list[Scored] = []
        for front in fronts:
            assign_crowding(front)
            if len(out) + len(front) <= self.pop_size:
                out.extend(front)
            else:
                need = self.pop_size - len(out)
                out.extend(sorted(front, key=lambda s: -s.crowding)[:need])
                break
        return out

    def _tournament(self, pop: Sequence[Scored]) -> Scored:
        a, b = self.rng.sample(list(pop), 2) if len(pop) > 1 else (pop[0], pop[0])
        if (a.rank, -a.crowding) <= (b.rank, -b.crowding):
            return a
        return b

    def run(self, seeds: Sequence[G]) -> EvolutionResult[G]:
        archive: dict[str, Scored] = {}
        evals = 0
        pop: list[Scored] = []
        for g in seeds:
            s = self._score(g, 0, "seed", archive)
            if s is not None:
                pop.append(s)
                evals += 1
        pop = self._select(pop) if pop else []
        history: list[dict] = []

        for gen in range(1, self.generations + 1):
            if not pop:
                break
            children: list[Scored] = []
            attempts = 0
            while len(children) < self.offspring and attempts < self.offspring * 4:
                attempts += 1
                if self.max_evaluations is not None and evals >= self.max_evaluations:
                    break
                parent = self._tournament(pop)
                mutated = self.mutate(parent.genome, self.rng)
                if mutated is None:
                    continue
                child_genome, origin = mutated
                s = self._score(child_genome, gen, origin, archive)
                if s is not None:
                    children.append(s)
                    evals += 1
            pop = self._select(pop + children)
            history.append(
                {
                    "generation": gen,
                    "evaluations": evals,
                    "front_size": sum(1 for s in pop if s.rank == 0),
                }
            )
            if self.max_evaluations is not None and evals >= self.max_evaluations:
                break

        feas_pool = [s for s in archive.values() if s.feasible] or list(
            archive.values()
        )
        front = non_dominated_sort(feas_pool)[0] if feas_pool else []
        return EvolutionResult(
            front=front, archive=archive, evaluations=evals, history=history
        )

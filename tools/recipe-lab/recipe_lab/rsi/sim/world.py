"""Synthetic routing world used to test the control plane without GPUs.

This is a *simulation*: it stands in for providers + a replay bank so the
self-evolution algorithms can be compared under controlled non-stationarity.
It does not substitute for ``vllm-sr benchmark`` runs; see the PR notes.

Model of the world
------------------
* A request has a domain and a latent difficulty in [0, 1].
* Model m answers correctly with probability
  ``0.03 + 0.94 * sigmoid(k * (cap_m + boost_m[domain] - difficulty))``.
  Correctness is a deterministic function of a per-(case, model) uniform
  draw, so every recipe is replayed on identical randomness (paired design).
* The router sees only a noisy difficulty estimate and a fixed capability
  *belief* per model (profiled at config time). Among a decision's
  ``modelRefs`` it picks the cheapest model whose belief clears
  ``estimate - margin``; otherwise the strongest. ``selection.margin`` is the
  tunable the long loop adjusts.
* Drift changes true capability or adds a model; beliefs go stale.
"""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SimModel:
    name: str
    cap: float
    cost: float
    latency_ms: float
    boost: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Domain:
    name: str
    weight: float
    a: float
    b: float


@dataclass(frozen=True)
class Case:
    case_id: str
    domain: str
    difficulty: float
    estimate: float
    length: float
    u: Mapping[str, float]


DEFAULT_DOMAINS = (
    Domain("chat", 0.35, 2.0, 6.0),
    Domain("general", 0.30, 3.0, 3.0),
    Domain("code", 0.20, 4.0, 3.0),
    Domain("math", 0.15, 5.0, 2.0),
)

DEFAULT_MODELS = (
    SimModel("m/tiny", 0.25, 0.2, 120.0),
    SimModel("m/small", 0.40, 0.5, 200.0),
    SimModel("m/coder", 0.45, 1.0, 260.0, {"code": 0.35}),
    SimModel("m/mid", 0.55, 1.2, 380.0),
    SimModel("m/large", 0.70, 3.0, 700.0),
    SimModel("m/xl", 0.85, 8.0, 1300.0),
)

NEW_MODEL = SimModel("m/new", 0.78, 1.6, 500.0)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class SimWorld:
    def __init__(
        self,
        *,
        models: Sequence[SimModel] = DEFAULT_MODELS,
        domains: Sequence[Domain] = DEFAULT_DOMAINS,
        sharpness: float = 9.0,
        est_noise: float = 0.08,
        future_models: Sequence[SimModel] = (NEW_MODEL,),
    ) -> None:
        self.domains = list(domains)
        self.k = sharpness
        self.est_noise = est_noise
        self._models: dict[str, SimModel] = {m.name: copy.deepcopy(m) for m in models}
        self._future = {m.name: copy.deepcopy(m) for m in future_models}
        self._all_names = list(self._models) + list(self._future)
        self.belief: dict[tuple[str, str], float] = {}
        for m in self._models.values():
            self._set_belief(m)
        self.version = 0

    # ----- world state -----
    def _set_belief(self, m: SimModel) -> None:
        for d in self.domains:
            self.belief[(m.name, d.name)] = m.cap + m.boost.get(d.name, 0.0)

    @property
    def models(self) -> list[SimModel]:
        return list(self._models.values())

    def model(self, name: str) -> SimModel:
        return self._models[name]

    def has(self, name: str) -> bool:
        return name in self._models

    def degrade(self, name: str, amount: float) -> None:
        self._models[name].cap -= amount
        self.version += 1

    def reprice(self, name: str, factor: float) -> None:
        self._models[name].cost *= factor
        self.version += 1

    def onboard(self, name: str) -> None:
        m = copy.deepcopy(self._future[name])
        self._models[name] = m
        self._set_belief(m)
        self.version += 1

    # ----- cases -----
    def sample_cases(self, rng: random.Random, n: int, prefix: str) -> list[Case]:
        weights = [d.weight for d in self.domains]
        out = []
        for i in range(n):
            dom = rng.choices(self.domains, weights)[0]
            diff = rng.betavariate(dom.a, dom.b)
            est = min(1.0, max(0.0, diff + rng.gauss(0.0, self.est_noise)))
            out.append(
                Case(
                    case_id=f"{prefix}-{i}",
                    domain=dom.name,
                    difficulty=diff,
                    estimate=est,
                    length=rng.lognormvariate(0.0, 0.35),
                    u={m: rng.random() for m in self._all_names},
                )
            )
        return out

    # ----- outcomes -----
    def p_correct(self, model: str, case: Case) -> float:
        m = self._models[model]
        cap = m.cap + m.boost.get(case.domain, 0.0)
        return 0.03 + 0.94 * _sigmoid(self.k * (cap - case.difficulty))

    def correct(self, model: str, case: Case) -> bool:
        return case.u[model] < self.p_correct(model, case)

    def cost(self, model: str, case: Case) -> float:
        return self._models[model].cost * case.length

    def latency(self, model: str, case: Case) -> float:
        return self._models[model].latency_ms * case.length


@dataclass(frozen=True)
class CompiledDecision:
    name: str
    domains: frozenset[str]
    catch_all: bool
    models: tuple[str, ...]
    margin: float


def compile_document(doc: Mapping[str, Any], world: SimWorld) -> list[CompiledDecision]:
    """Interpret the recipe subset the simulator understands (see evolve.recipe)."""
    from recipe_lab.rsi.evolve import recipe as R

    out = []
    for d in R.decisions(dict(doc)):
        doms = frozenset(R.decision_domains(d))
        models = tuple(
            sorted(
                (m for m in R.model_names(d) if world.has(m)),
                key=lambda m: world.model(m).cost,
            )
        )
        margin = float((d.get("selection") or {}).get("margin", 0.0))
        out.append(CompiledDecision(d["name"], doms, not doms, models, margin))
    return out


def route(
    compiled: Iterable[CompiledDecision], world: SimWorld, case: Case
) -> tuple[str, str] | None:
    for dec in compiled:
        if dec.catch_all or case.domain in dec.domains:
            if not dec.models:
                return None
            for m in dec.models:
                if world.belief[(m, case.domain)] >= case.estimate - dec.margin:
                    return dec.name, m
            strongest = max(dec.models, key=lambda m: world.belief[(m, case.domain)])
            return dec.name, strongest
    return None

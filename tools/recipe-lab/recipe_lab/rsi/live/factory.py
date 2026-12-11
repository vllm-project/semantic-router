"""Compose the RSI loop for a live router from an intent file.

The intent stays short. Everything else has a default and can be replaced by
registering an adapter kind, so a new evidence source or actuator never touches
the orchestrator (ports and adapters, with small registries as factories).

Minimal intent::

    spec:
      profile: cost_saver
      inventory:
        models: [{name: small, cost_class: low}, {name: large, cost_class: high}]
      constraints: {quality: {min_quality: 0.8}}
      runtime_bindings:
        replay_path: .vllm-sr/router-replay.jsonl
        config_path: .vllm-sr/rsi/active.yaml
"""

from __future__ import annotations

import dataclasses
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from recipe_lab.rsi.configspace import default_space
from recipe_lab.rsi.d3 import (
    CountingBackend,
    D3Client,
    D3ItemProposer,
    NullClient,
    TrustBook,
)
from recipe_lab.rsi.diagnoser_stat import OutcomeStatsDiagnoser
from recipe_lab.rsi.evaluator_stat import StatisticalReplayEvaluator
from recipe_lab.rsi.evolve.ladder import BayesianLadderProposer
from recipe_lab.rsi.evolve.space_proposers import SpaceBOProposer, SpaceEvolveProposer
from recipe_lab.rsi.live.actuator import FileActuator
from recipe_lab.rsi.live.backend import LiveReplayBackend
from recipe_lab.rsi.live.renderer import load_base, render_router_config
from recipe_lab.rsi.models import IntentSpec, InventorySnapshot
from recipe_lab.rsi.orchestrator import RSIOrchestrator
from recipe_lab.rsi.registry import build_registry
from recipe_lab.rsi.replay_evidence import ReplayEvidence
from recipe_lab.rsi.store import FileLedger
from recipe_lab.rsi.validate import CandidateValidator, real_schema_errors

_COST_RANK = {"low": 0, "mid_low": 1, "mid": 2, "mid_high": 3, "high": 4}
PROPOSER_ALIASES = {"d3": "d3_items", "bo": "space_bo", "evolve": "space_evolve"}


@dataclass
class LiveSettings:
    """What ``runtime_bindings`` may say; every field has a default."""

    replay_path: str = ".vllm-sr/router-replay.jsonl"
    config_path: str = ".vllm-sr/rsi/active.yaml"
    reload_command: str | None = None
    base_config: str | None = None  # the operator's router config; recipes are embedded in it
    router_mgmt_url: str | None = None  # set with evidence: replay_api
    outcomes_path: str | None = None  # graded verdicts joined to replay by id
    domains: list[str] | None = None  # the router's domain labels; default: the standard set
    evidence: str = "replay_file"
    actuator: str = "file"
    d3_model: str = "vllm-sr/d3-flash"
    budget: int = 64
    seed: int = 0
    internal_llm: bool = True  # RSI's own LLM calls go through this router (alias vllm-sr/rsi-internal)
    internal_models: list[str] | None = None
    capture_answers: bool = False  # keep answer text in replay so graders can read it
    estimator: str = "legacy"  # legacy | shrink | dr: how unseen outcomes are estimated
    explore_rate: float = 0.1  # share of requests the router also runs on another model
    explore_max_cost: float | None = None  # per-sampled-request budget for those extra runs
    meta_every: int = 8  # rounds between meta tuning of the improver itself; 0 = off
    meta_seeds: int = 4
    meta_proposals: int = 4

    @classmethod
    def from_intent(cls, intent: IntentSpec) -> "LiveSettings":
        rb = dict(intent.runtime_bindings or {})
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in rb.items() if k in known})


# ---- adapter registries (kind -> factory) ---------------------------------
def _replay_api(s: LiveSettings) -> ReplayEvidence:
    from recipe_lab.rsi.live.replay_api import fetch_records

    url = s.router_mgmt_url or "http://127.0.0.1:8080"
    return ReplayEvidence(lambda: fetch_records(url))


def _file_actuator(s: LiveSettings) -> FileActuator:
    base = load_base(s.base_config)
    render = (
        (lambda doc: render_router_config(
            base, doc, s.internal_models if s.internal_llm else None))
        if base is not None else None
    )
    return FileActuator(s.config_path, reload_command=s.reload_command, render=render)


EVIDENCE: dict[str, Callable[[LiveSettings], Any]] = {
    "replay_file": lambda s: ReplayEvidence.from_file(s.replay_path),
    "replay_api": _replay_api,
}
ACTUATORS: dict[str, Callable[[LiveSettings], Any]] = {"file": _file_actuator}


class ReplayInventory:
    """Models declared in the intent, cheapest first (observed cost, else cost class)."""

    def __init__(self, models: list[str] | None, items: Callable[[], list[dict]]) -> None:
        self._models, self._items = list(models or []), items

    def snapshot(self, intent: IntentSpec) -> InventorySnapshot:
        declared = [m if isinstance(m, str) else str(m.get("name")) for m in intent.models]
        classes = {
            str(m.get("name")): _COST_RANK.get(str(m.get("cost_class")), 2)
            for m in intent.models
            if isinstance(m, dict)
        }
        names = list(dict.fromkeys(self._models + declared))
        spend: dict[str, list[float]] = {}
        for it in self._items():
            if "model" in it and "cost" in it:
                spend.setdefault(str(it["model"]), []).append(float(it["cost"]))
        if not names:  # nothing declared: use what the router actually served
            names = sorted(spend)
        mean = {m: sum(v) / len(v) for m, v in spend.items()}
        names.sort(key=lambda m: (m not in mean, mean.get(m, 0.0), classes.get(m, 2)))
        return InventorySnapshot(
            models=names,
            providers=[{"name": p.name, "base_url": p.base_url} for p in intent.providers],
            cost_order=list(names),
        )


def _d3_client(s: LiveSettings, workdir: Path):
    if os.environ.get("VLLM_SR_API_KEY"):
        return D3Client(s.d3_model, cache_dir=workdir / "d3cache"), True
    return NullClient(), False  # no key: BO and evolution still run, d3 is skipped


def _proposer_names(intent: IntentSpec) -> list[str]:
    spec = (intent.raw.get("spec") if "spec" in intent.raw else intent.raw) or {}
    given = (spec.get("long_loop") or {}).get("proposers")
    names = given or ["d3_items"]
    return [PROPOSER_ALIASES.get(n, n) for n in names]


def build_orchestrator(
    intent: IntentSpec,
    workdir: str | Path,
    *,
    settings: LiveSettings | None = None,
    models: list[str] | None = None,
    client: Any = None,
) -> RSIOrchestrator:
    s = settings or LiveSettings.from_intent(intent)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    intent = dataclasses.replace(
        intent,
        long_loop=dataclasses.replace(
            intent.long_loop,
            topology_enabled=True,
            proposers=_proposer_names(intent),
        ),
    )

    if s.internal_llm and not s.internal_models:
        s.internal_models = [m if isinstance(m, str) else str(m.get("name")) for m in intent.models]
    evidence = EVIDENCE[s.evidence](s)
    from recipe_lab.rsi.live.archive import ReplayArchive

    # the router's store is a rolling window: keep what leaves it
    evidence = ReplayEvidence(ReplayArchive(evidence.records, workdir / "replay-archive.jsonl").records)
    if s.outcomes_path:
        from recipe_lab.rsi.live.outcomes import join_outcomes

        evidence = ReplayEvidence(join_outcomes(evidence.records, s.outcomes_path))

    def items() -> list[dict]:
        return evidence.query("latest", None).items  # type: ignore[arg-type]

    inventory = ReplayInventory(models, items)

    def eligible() -> list[str]:
        return inventory.snapshot(intent).eligible(intent.redlines.never_route)

    backend = LiveReplayBackend(
        items, eligible, seed=s.seed, estimator=s.estimator,
        propensity=(s.explore_rate / max(len(eligible()) - 1, 1)) if s.explore_rate else None,
    )
    counted = CountingBackend(backend)
    space = default_space(capabilities=backend.capabilities)
    d3_client, d3_on = (client, True) if client is not None else _d3_client(s, workdir)
    trust = TrustBook(state_path=workdir / "d3_trust.json")
    from recipe_lab.rsi.meta import ImproverPolicy

    policy = ImproverPolicy.load(workdir / "improver_policy.json")
    rng = random.Random(s.seed)
    extra: dict[str, Any] = {
        "bayes_ladder": BayesianLadderProposer(counted, rng=random.Random(s.seed + 1)),
        "space_bo": SpaceBOProposer(counted, space, evidence, rng=random.Random(s.seed + 2)),
        "space_evolve": SpaceEvolveProposer(
            counted, space, evidence, rng=random.Random(s.seed + 3),
            max_evaluations=s.budget, pop_size=policy.ga_pop, offspring=policy.ga_offspring,
        ),
        "d3_items": D3ItemProposer(
            counted, space, evidence, d3_client,
            budget=s.budget, refine=True, policy=policy,
            ledger=FileLedger(workdir / "ledger.jsonl"), trust=trust,
            rng=random.Random(rng.random()),
        ),
    }
    orch = RSIOrchestrator(
        intent=intent,
        workdir=workdir,
        inventory=inventory,
        evidence=evidence,
        diagnoser=OutcomeStatsDiagnoser(),
        evaluator=StatisticalReplayEvaluator(backend, seed=s.seed),
        actuator=ACTUATORS[s.actuator](s),
        registry=build_registry(extra),
        validator=CandidateValidator((real_schema_errors,)),
    )
    orch.telemetry = {"backend": counted, "d3": extra["d3_items"], "d3_enabled": d3_on}  # type: ignore[attr-defined]
    _adopt_existing_config(orch, s.domains, s)
    return orch


def _adopt_existing_config(
    orch: RSIOrchestrator, domains: list[str] | None = None, settings: LiveSettings | None = None
) -> None:
    """Start from the deployed recipe (or a fresh one), made to record domains."""
    if orch.versions.get_active() is not None:
        return
    settings = settings or LiveSettings()
    from recipe_lab.rsi.bootstrap import bootstrap_version
    from recipe_lab.rsi.live.coverage import DEFAULT_DOMAINS, cover_domains
    from recipe_lab.rsi.models import _stable_digest
    from recipe_lab.rsi.resolve import resolve_goal

    inv = orch.inventory.snapshot(orch.intent)
    goal = resolve_goal(orch.intent, inv)
    v = bootstrap_version(orch.intent, inv, goal)
    current = orch.actuator.current_config()
    doc = current if current.get("recipes") else v.document
    covered = cover_domains(doc, domains or DEFAULT_DOMAINS)
    if settings.explore_rate:
        from recipe_lab.rsi.live.exploration import ensure_exploration

        covered = ensure_exploration(
            covered, orch.inventory.snapshot(orch.intent).eligible(orch.intent.redlines.never_route),
            rate=settings.explore_rate, max_cost=settings.explore_max_cost,
            capture=settings.capture_answers,
        )
    v.document, v.config_digest = covered, _stable_digest(covered)
    if covered != current:
        orch.actuator.apply(covered, mode="full", traffic_percent=100)
    orch.versions.put(v, activate=True)
    orch.ledger.append(
        "version.adopted" if current.get("recipes") else "version.bootstrap",
        {"version_id": v.id, "config_digest": v.config_digest},
    )

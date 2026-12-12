"""Compose the RSI loop for a live router from an intent file.

The intent stays short. Everything else has a default and can be replaced by
registering an adapter kind, so a new evidence source or actuator never touches
the orchestrator (ports and adapters, with small registries as factories).

Minimal intent (models can come from the router's base config)::

    spec:
      profile: quality_then_cost
      autonomy: {mode: auto}
      runtime_bindings:
        evidence: replay_api
        router_mgmt_url: http://127.0.0.1:8080
        base_config: .vllm-sr/config.yaml
        config_path: .vllm-sr/config.yaml
"""

from __future__ import annotations

import dataclasses
import os
import json
import urllib.request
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
    d3_local_url: str | None = None  # the real d3 served on this machine (no hosted key needed)
    d3_retrain: bool = False  # learn from replay truth and retrain the local d3 when the data says so
    d3_dir: str = "/mnt/scratch/ben"  # weights, checkpoints and training items
    d3_container: str = "d3-local"
    budget: int = 64
    seed: int = 0
    prune: bool = True  # let the configuration earn its size: remove what is shown to be unneeded
    prune_every: int = 2
    prune_alpha: float = 0.05
    prune_cost_tol: float = 0.05
    complexity_penalty: float = 0.002
    protect: list[str] | None = None
    live_canary: bool = False  # canary tier = real scoped canary on the router, not a replay draw
    canary_min_n: int = 60
    canary_timeout_s: float = 1800.0
    agent_plugins: int = 0  # let the router-served agent write up to N proposers (admission still applies)
    router_url: str = "http://127.0.0.1:8899"
    plugin_dir: str | None = None  # user-written proposer plugins, admitted automatically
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


def _attach_plugins(orch: Any, extra: dict[str, Any], backend: Any, space: Any, workdir: Path, s: LiveSettings) -> None:
    """Admit user plugins, load the admitted ones, and track their gate record."""
    from recipe_lab.rsi.extend import PluginProposer, PluginStore, admit, perturbed_scenarios

    store = PluginStore(workdir / "plugins")

    def bench(src: str, strict: bool = False) -> Any:
        from recipe_lab.rsi.evolve.space_proposers import build_context
        from recipe_lab.rsi.resolve import resolve_goal

        inv = orch.inventory.snapshot(orch.intent)
        goal = resolve_goal(orch.intent, inv)
        active_v = orch.versions.get_active()
        ctx = build_context(inv, orch.intent, orch.evidence, goal, domain_labels=())
        scen = perturbed_scenarios(active_v.document, space, ctx, random.Random(s.seed), n=6)
        return admit(src, backend, goal, scen, require_isolation=strict)

    if s.plugin_dir and Path(s.plugin_dir).is_dir() and orch.versions.get_active() is not None:
        for f in sorted(Path(s.plugin_dir).glob("*.py")):
            src = f.read_text(encoding="utf-8")
            if not store.is_known(f.stem, src):
                store.save(f.stem, src, bench(src).to_dict())
    if s.agent_plugins and orch.versions.get_active() is not None:
        from recipe_lab.rsi.extend import PluginWriter
        from recipe_lab.rsi.feedback import FeedbackIntake, RouterLLM

        have = [n for n, _ in store.active() if n.startswith("agent_")]
        if len(have) < s.agent_plugins:
            intake = FeedbackIntake(s.outcomes_path) if s.outcomes_path else None
            writer = PluginWriter(RouterLLM(s.router_url), lambda x: bench(x, True), intake=intake)
            src, _ = writer.write(
                "Write a proposer for an LLM router. Goal: cut cost while keeping answer quality; "
                "the document lists decisions with modelRefs and algorithm thresholds."
            )
            if src:
                store.save(f"agent_{len(have)}", src, bench(src, True).to_dict())
    active = store.active()
    for name, src in active:
        extra[name] = PluginProposer(name, src, backend, require_isolation=name.startswith("agent_"))
    orch.registry.update({n: extra[n] for n, _ in active})
    for n, _ in active:
        if n not in orch.intent.long_loop.proposers:
            orch.intent.long_loop.proposers.append(n)

    def track(candidates: Any, verdicts: Any, picked: Any) -> None:
        by: dict[str, list[Any]] = {}
        for c in candidates:
            by.setdefault(c.id, [])
        for v in verdicts:
            by.setdefault(v.candidate_id, []).append(v)
        count: dict[str, list[int]] = {}
        for c in candidates:
            if c.proposer in extra and any(c.proposer == n for n, _ in active):
                ok = by[c.id] and all(v.result.name == "PASS" for v in by[c.id])
                row = count.setdefault(c.proposer, [0, 0])
                row[0] += 1
                row[1] += int(bool(ok))
        for name, (proposed, passed) in count.items():
            store.record(name, proposed, passed)

    orch.round_hooks = [*getattr(orch, "round_hooks", []), track]


def _prune_proposer(backend: Any, s: LiveSettings) -> dict[str, Any]:
    if not s.prune:
        return {}
    from recipe_lab.rsi.prune import PruneConfig, PrunerProposer, default_protection

    from recipe_lab.rsi.live.coverage import DEFAULT_DOMAINS

    prot = default_protection(s.domains or DEFAULT_DOMAINS, s.protect or [])
    cfg = PruneConfig(alpha=s.prune_alpha, cost_tol=s.prune_cost_tol)
    return {"prune": PrunerProposer(backend, cfg=cfg, protected=prot, every=s.prune_every)}


def _file_actuator(s: LiveSettings) -> FileActuator:
    base = load_base(s.base_config)

    def internal_order() -> list[str]:
        from recipe_lab.rsi.live.renderer import rank_internal

        recs = getattr(s, "_internal_records", lambda: [])()
        return rank_internal(list(s.internal_models or []), recs)

    render = (
        (lambda doc: render_router_config(
            base, doc, internal_order if s.internal_llm else None))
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


def _probe_local_d3(url: str) -> bool:
    try:
        with urllib.request.urlopen(url.rsplit("/v1/", 1)[0] + "/health", timeout=2) as r:
            return json.loads(r.read()).get("status") == "ready"
    except Exception:  # noqa: BLE001
        return False


def _d3_client(s: LiveSettings, workdir: Path):
    """Prefer a local d3, then the hosted API, then continue without d3."""
    from recipe_lab.rsi.d3.local import LOCAL_URL, LocalD3Client

    url = s.d3_local_url or (LOCAL_URL if _probe_local_d3(LOCAL_URL) else None)
    if url:
        s.d3_local_url = url
        return LocalD3Client("base", url=url, cache_dir=workdir / "d3cache"), True
    if os.environ.get("VLLM_SR_API_KEY"):
        return D3Client(s.d3_model, cache_dir=workdir / "d3cache"), True
    return NullClient(), False  # BO and evolution still run


def _attach_d3_lifecycle(orch: Any, proposer: Any, client: Any, workdir: Path, s: LiveSettings) -> None:
    from recipe_lab.rsi.d3.dataset import ItemStore
    from recipe_lab.rsi.d3.docker_d3 import DockerD3
    from recipe_lab.rsi.d3.lifecycle import D3Lifecycle
    from recipe_lab.rsi.d3.retrain import Registry, RetrainController

    root = Path(s.d3_dir)
    store = ItemStore(root / "d3data" / "live_items.jsonl")
    reg = Registry(workdir / "d3_registry.json")
    trainer = DockerD3(s.d3_container, host_root=str(root))
    cur = reg.current()
    trainer.serving = cur.pkg if cur else str(root / "d3-flash")
    ctl = RetrainController(
        store, reg, trainer,
        base_pkg=str(root / "d3-flash"), ckpt_dir=str(root / "d3ckpt" / "live"),
    )
    life = D3Lifecycle(ctl, store, proposer, client)
    orch.round_hooks = [*getattr(orch, "round_hooks", []), life]
    orch.telemetry["d3_lifecycle"] = life  # type: ignore[attr-defined]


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
            proposers=_proposer_names(intent) + (
                ["prune"] if s.prune and "prune" not in _proposer_names(intent) else []
            ),
        ),
    )

    if not intent.models and s.base_config:
        from recipe_lab.rsi.live.renderer import load_base

        base = load_base(s.base_config) or {}
        names = [m["name"] for m in (base.get("providers") or {}).get("models") or [] if m.get("name")]
        if names:
            intent = dataclasses.replace(intent, models=[{"name": n} for n in names])
    if s.internal_llm and not s.internal_models:
        s.internal_models = [m if isinstance(m, str) else str(m.get("name")) for m in intent.models]
    evidence = EVIDENCE[s.evidence](s)
    from recipe_lab.rsi.live.archive import ReplayArchive

    # the router's store is a rolling window: keep what leaves it
    archive = ReplayArchive(evidence.records, workdir / "replay-archive.jsonl")
    from recipe_lab.rsi.live.renderer import INTERNAL_RECIPE

    # the router's own internal calls (judge, writer) are not user traffic: keep them out of learning
    evidence = ReplayEvidence(lambda: [r for r in archive.records() if r.get("recipe") != INTERNAL_RECIPE])
    internal_records = lambda: [r for r in archive.records() if r.get("recipe") == INTERNAL_RECIPE]  # noqa: E731
    if s.outcomes_path:
        from recipe_lab.rsi.live.outcomes import join_outcomes

        internal_records = join_outcomes(internal_records, s.outcomes_path)
    s._internal_records = internal_records  # type: ignore[attr-defined]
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
        **_prune_proposer(counted, s),
        "d3_items": D3ItemProposer(
            counted, space, evidence, d3_client,
            budget=s.budget, refine=True, policy=policy,
            ledger=FileLedger(workdir / "ledger.jsonl"), trust=trust,
            rng=random.Random(rng.random()),
            oracle=s.d3_retrain,
        ),
    }
    orch = RSIOrchestrator(
        intent=intent,
        workdir=workdir,
        inventory=inventory,
        evidence=evidence,
        diagnoser=OutcomeStatsDiagnoser(),
        evaluator=StatisticalReplayEvaluator(
            backend, seed=s.seed, complexity_penalty=s.complexity_penalty if s.prune else 0.0
        ),
        actuator=ACTUATORS[s.actuator](s),
        registry=build_registry(extra),
        validator=CandidateValidator((real_schema_errors,)),
    )
    orch.telemetry = {"backend": counted, "d3": extra["d3_items"], "d3_enabled": d3_on}  # type: ignore[attr-defined]
    if s.d3_retrain and d3_on:
        _attach_d3_lifecycle(orch, extra["d3_items"], d3_client, workdir, s)
    _adopt_existing_config(orch, s.domains, s)
    _attach_plugins(orch, extra, counted, space, workdir, s)
    if s.live_canary:
        from recipe_lab.rsi.live.canary import LiveCanaryEvaluator, ScopedCanary

        orch.evaluator = LiveCanaryEvaluator(
            orch.evaluator,
            ScopedCanary(
                apply=lambda d: orch.actuator.apply(d, mode="full", traffic_percent=100),
                records=evidence.records, min_n=s.canary_min_n, timeout_s=s.canary_timeout_s,
            ),
        )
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

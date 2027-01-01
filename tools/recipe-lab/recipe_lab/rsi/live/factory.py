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
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recipe_lab.rsi.configspace import default_space
from recipe_lab.rsi.d3 import CountingBackend
from recipe_lab.rsi.d3.client import build_decision_client
from recipe_lab.rsi.diagnoser_stat import OutcomeStatsDiagnoser
from recipe_lab.rsi.evaluator_stat import StatisticalReplayEvaluator
from recipe_lab.rsi.evolve.d3_stage_bo import D3StageBOProposer
from recipe_lab.rsi.live.actuator import FileActuator
from recipe_lab.rsi.live.backend import LiveReplayBackend
from recipe_lab.rsi.live.outcomes import join_outcomes
from recipe_lab.rsi.live.renderer import load_base, render_router_config
from recipe_lab.rsi.models import IntentSpec, InventorySnapshot
from recipe_lab.rsi.orchestrator import NotDeployed, RSIOrchestrator
from recipe_lab.rsi.registry import build_registry
from recipe_lab.rsi.replay_evidence import ReplayEvidence
from recipe_lab.rsi.validate import CandidateValidator, real_schema_errors

_COST_RANK = {"low": 0, "mid_low": 1, "mid": 2, "mid_high": 3, "high": 4}
PROPOSER_ALIASES = {
    "d3": "d3_stage_bo",
    "d3_items": "d3_stage_bo",
    "bo": "d3_stage_bo",
    "stage_bo": "d3_stage_bo",
    "evolve": "d3_stage_bo",
    "space_bo": "d3_stage_bo",
    "space_evolve": "d3_stage_bo",
    "bayes_ladder": "d3_stage_bo",
    "prune": "d3_stage_bo",
    "sae": "d3_stage_bo",
    "space_sae": "d3_stage_bo",
}
# Strict live RSI uses a single search algorithm: pluggable decision model + STAGE-BO.
LIVE_PROPOSERS = ("d3_stage_bo",)
ALLOWED_LIVE_PROPOSERS = ("d3_stage_bo",)


@dataclass
class LiveSettings:
    """What ``runtime_bindings`` may say; every field has a default."""

    replay_path: str = ".vllm-sr/router-replay.jsonl"
    config_path: str = ".vllm-sr/rsi/active.yaml"
    reload_command: str | None = None
    base_config: str | None = (
        None  # the operator's router config; recipes are embedded in it
    )
    router_mgmt_url: str | None = None  # set with evidence: replay_api
    outcomes_path: str | None = None  # graded verdicts joined to replay by id
    domains: list[str] | None = (
        None  # the router's domain labels; default: the standard set
    )
    evidence: str = "replay_file"
    actuator: str = ""  # default: "management" when router_mgmt_url is set, else "file"
    decision_backend: str = (
        "auto"  # auto | hosted_d3 | local_d3 | router_llm | openai_chat | none
    )
    decision_model: str | None = None
    decision_url: str | None = None
    d3_model: str = "vllm-sr/d3-flash"
    d3_url: str | None = None  # optional endpoint for remote d3
    d3_local_url: str | None = (
        None  # the real d3 served on this machine (no hosted key needed)
    )
    d3_retrain: bool = False  # off: config search no longer uses d3 proposals
    d3_dir: str = "/mnt/scratch/ben"  # weights, checkpoints and training items
    d3_container: str = "d3-local"
    budget: int = 64
    seed: int = 0
    prune: bool = (
        True  # let the configuration earn its size: remove what is shown to be unneeded
    )
    prune_every: int = 2
    prune_alpha: float = 0.05
    prune_cost_tol: float = 0.05
    complexity_penalty: float = 0.002
    protect: list[str] | None = None
    live_canary: bool = (
        False  # canary tier = real scoped canary on the router, not a replay draw
    )
    canary_min_n: int = 60
    canary_timeout_s: float = 1800.0
    canary_poll_s: float = 15.0
    mgmt_token_env: str = "VSR_MGMT_TOKEN"  # bearer for management / replay_api
    agent_plugins: int = (
        1  # agent writes proposers via rsi-internal; admission still applies (0 disables)
    )
    agent_strict_isolation: bool = (
        False  # True refuses agent code without bwrap/unshare
    )
    router_url: str = "http://127.0.0.1:8899"
    plugin_dir: str | None = (
        None  # user-written proposer plugins, admitted automatically
    )
    internal_llm: bool = (
        True  # RSI's own LLM calls go through this router (alias vllm-sr/rsi-internal)
    )
    internal_models: list[str] | None = None
    internal_rank_min_n: int = (
        4  # labeled internal calls before a cheaper model may lead
    )
    internal_probes_per_round: int = (
        3  # known-answer probes each round for rank_internal
    )
    capture_answers: bool = False  # keep answer text in replay so graders can read it
    estimator: str = "legacy"  # legacy | shrink | dr: how unseen outcomes are estimated
    explore_rate: float = 0.3  # share of requests the router also runs on another model
    explore_max_cost: float | None = (
        None  # per-sampled-request budget for those extra runs
    )
    meta_every: int = 8  # rounds between meta tuning of the improver itself; 0 = off
    meta_seeds: int = 4
    meta_proposals: int = 4

    def __post_init__(self) -> None:
        if not self.actuator:
            self.actuator = "management" if self.router_mgmt_url else "file"

    @classmethod
    def from_intent(cls, intent: IntentSpec) -> LiveSettings:
        rb = dict(intent.runtime_bindings or {})
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in rb.items() if k in known})


# ---- adapter registries (kind -> factory) ---------------------------------
def _replay_api(s: LiveSettings) -> ReplayEvidence:
    from recipe_lab.rsi.live.replay_api import fetch_records

    url = s.router_mgmt_url or "http://127.0.0.1:8080"
    token = os.environ.get(s.mgmt_token_env) or os.environ.get("VLLM_SR_API_KEY")
    return ReplayEvidence(lambda: fetch_records(url, token=token))


def _file_actuator(s: LiveSettings) -> FileActuator:
    base = load_base(s.base_config)

    def internal_order() -> list[str]:
        from recipe_lab.rsi.live.renderer import rank_internal

        recs = getattr(s, "_internal_records", lambda: [])()
        return rank_internal(
            list(s.internal_models or []),
            recs,
            min_n=int(getattr(s, "internal_rank_min_n", 4) or 4),
        )

    render = (
        (
            lambda doc, *, canary_document=None, canary_percent=0.0: render_router_config(
                base,
                doc,
                internal_order if s.internal_llm else None,
                explore=s.explore_rate,
                canary_document=canary_document,
                canary_percent=canary_percent,
            )
        )
        if base is not None
        else None
    )
    return FileActuator(s.config_path, reload_command=s.reload_command, render=render)


def _mgmt_actuator(s: LiveSettings):
    from recipe_lab.rsi.live.mgmt_actuator import ManagementActuator

    base = load_base(s.base_config)

    def internal_order() -> list[str]:
        from recipe_lab.rsi.live.renderer import rank_internal

        recs = getattr(s, "_internal_records", lambda: [])()
        return rank_internal(
            list(s.internal_models or []),
            recs,
            min_n=int(getattr(s, "internal_rank_min_n", 4) or 4),
        )

    render = (
        (
            lambda doc, *, canary_document=None, canary_percent=0.0: render_router_config(
                base,
                doc,
                internal_order if s.internal_llm else None,
                explore=s.explore_rate,
                canary_document=canary_document,
                canary_percent=canary_percent,
            )
        )
        if base is not None
        else None
    )
    token = os.environ.get(s.mgmt_token_env) or os.environ.get("VLLM_SR_API_KEY")
    return ManagementActuator(
        s.router_mgmt_url or "http://127.0.0.1:8080",
        token=token,
        render=render,
    )


def _attach_plugins(
    orch: Any,
    extra: dict[str, Any],
    backend: Any,
    space: Any,
    workdir: Path,
    s: LiveSettings,
) -> None:
    """Admit user plugins, load the admitted ones, and track their gate record."""
    from recipe_lab.rsi.extend import (
        PluginProposer,
        PluginStore,
        admit,
        perturbed_scenarios,
    )

    store = PluginStore(workdir / "plugins")

    def bench(src: str, strict: bool | None = None) -> Any:
        from recipe_lab.rsi.evolve.space_proposers import build_context
        from recipe_lab.rsi.resolve import resolve_goal

        inv = orch.inventory.snapshot(orch.intent)
        goal = resolve_goal(orch.intent, inv)
        active_v = orch.versions.get_active()
        ctx = build_context(inv, orch.intent, orch.evidence, goal, domain_labels=())
        scen = perturbed_scenarios(
            active_v.document, space, ctx, random.Random(s.seed), n=6
        )
        use_strict = s.agent_strict_isolation if strict is None else strict

        def _stats(_doc: dict) -> dict:
            return {
                "cost_order": list(inv.cost_order or inv.models),
                "never_route": list(orch.intent.redlines.never_route),
            }

        return admit(
            src, backend, goal, scen, require_isolation=use_strict, stats=_stats
        )

    if (
        s.plugin_dir
        and Path(s.plugin_dir).is_dir()
        and orch.versions.get_active() is not None
    ):
        for f in sorted(Path(s.plugin_dir).glob("*.py")):
            src = f.read_text(encoding="utf-8")
            if not store.is_known(f.stem, src):
                store.save(f.stem, src, bench(src).to_dict())
    active = store.active()
    for name, src in active:
        extra[name] = PluginProposer(
            name, src, backend, require_isolation=name.startswith("agent_")
        )
    orch.registry.update({n: extra[n] for n, _ in active})
    for n, _ in active:
        if n not in orch.intent.long_loop.proposers:
            orch.intent.long_loop.proposers.append(n)

    # Closed loop: RSI generative work through the router; agents fill each round.
    if s.internal_llm or s.agent_plugins:
        from recipe_lab.rsi.live.internal import InternalLoop

        loop = InternalLoop(orch, s, store, bench=bench)
        orch.round_hooks = [*getattr(orch, "round_hooks", []), loop]
        orch.telemetry = {**getattr(orch, "telemetry", {}), "internal": loop}


def _prune_protection(s: LiveSettings):
    from recipe_lab.rsi.live.coverage import DEFAULT_DOMAINS
    from recipe_lab.rsi.prune import default_protection

    return default_protection(s.domains or DEFAULT_DOMAINS, s.protect or [])


EVIDENCE: dict[str, Callable[[LiveSettings], Any]] = {
    "replay_file": lambda s: ReplayEvidence.from_file(s.replay_path),
    "replay_api": _replay_api,
}
ACTUATORS: dict[str, Callable[[LiveSettings], Any]] = {
    "file": _file_actuator,
    "management": _mgmt_actuator,
    "mgmt": _mgmt_actuator,
}


class ReplayInventory:
    """Models declared in the intent, cheapest first (observed cost, else cost class)."""

    def __init__(
        self, models: list[str] | None, items: Callable[[], list[dict]]
    ) -> None:
        self._models, self._items = list(models or []), items

    def snapshot(self, intent: IntentSpec) -> InventorySnapshot:
        declared = [
            m if isinstance(m, str) else str(m.get("name")) for m in intent.models
        ]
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
            providers=[
                {"name": p.name, "base_url": p.base_url} for p in intent.providers
            ],
            cost_order=list(names),
        )


def _proposer_names(intent: IntentSpec) -> list[str]:
    spec = (intent.raw.get("spec") if "spec" in intent.raw else intent.raw) or {}
    given = (spec.get("long_loop") or {}).get("proposers") or list(
        intent.long_loop.proposers or ()
    )
    names = [PROPOSER_ALIASES.get(n, n) for n in (given or list(LIVE_PROPOSERS))]
    collapsed: list[str] = []
    for n in names:
        n = PROPOSER_ALIASES.get(n, n)
        if n in ALLOWED_LIVE_PROPOSERS and n not in collapsed:
            collapsed.append(n)
    return collapsed or ["d3_stage_bo"]


def build_orchestrator(
    intent: IntentSpec,
    workdir: str | Path,
    *,
    settings: LiveSettings | None = None,
    models: list[str] | None = None,
    client: Any = None,
    adopt: bool = True,
) -> RSIOrchestrator:
    """The live orchestrator. ``adopt`` lets it take over and deploy the Router's
    current recipe when it has no version yet; a read-only caller passes False."""
    s = settings or LiveSettings.from_intent(intent)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if s.internal_llm and not s.outcomes_path:
        s.outcomes_path = str(workdir / "outcomes.jsonl")
    intent = dataclasses.replace(
        intent,
        long_loop=dataclasses.replace(
            intent.long_loop,
            topology_enabled=True,
            proposers=_proposer_names(intent),
        ),
    )

    if not intent.models and s.base_config:
        from recipe_lab.rsi.live.renderer import load_base

        base = load_base(s.base_config) or {}
        names = [
            m["name"]
            for m in (base.get("providers") or {}).get("models") or []
            if m.get("name")
        ]
        if names:
            intent = dataclasses.replace(intent, models=[{"name": n} for n in names])
    if s.internal_llm and not s.internal_models:
        s.internal_models = [
            m if isinstance(m, str) else str(m.get("name")) for m in intent.models
        ]
    evidence = EVIDENCE[s.evidence](s)
    from recipe_lab.rsi.live.archive import ReplayArchive

    # the router's store is a rolling window: keep what leaves it
    archive = ReplayArchive(evidence.records, workdir / "replay-archive.jsonl")
    from recipe_lab.rsi.live.renderer import INTERNAL_ALIAS, INTERNAL_RECIPE

    # the router's own internal calls (judge, writer) are not user traffic: keep them out of learning
    def _is_internal(r: dict) -> bool:
        if r.get("recipe") == INTERNAL_RECIPE:
            return True
        orig = str(r.get("original_model") or r.get("requested_model") or "")
        return INTERNAL_ALIAS in orig or orig.endswith("rsi-internal")

    evidence = ReplayEvidence(
        lambda: [r for r in archive.records() if not _is_internal(r)]
    )
    internal_records = lambda: [r for r in archive.records() if _is_internal(r)]
    s._internal_records = internal_records  # type: ignore[attr-defined]
    if s.outcomes_path:
        evidence = ReplayEvidence(join_outcomes(evidence.records, s.outcomes_path))

    def items() -> list[dict]:
        return evidence.query("latest", None).items  # type: ignore[arg-type]

    def measured() -> list[dict]:
        bundle = evidence.query("latest", None)  # type: ignore[arg-type]
        return bundle.items + bundle.errors

    inventory = ReplayInventory(models, items)

    def eligible() -> list[str]:
        return inventory.snapshot(intent).eligible(intent.redlines.never_route)

    backend = LiveReplayBackend(
        measured,
        eligible,
        seed=s.seed,
        estimator=s.estimator,
        propensity=(
            (s.explore_rate / max(len(eligible()) - 1, 1)) if s.explore_rate else None
        ),
    )
    counted = CountingBackend(backend)
    space = default_space(
        enabled=s.domains,
        capabilities=tuple(backend.capabilities) or ("single_turn",),
    )
    if s.live_canary and not (s.domains and "protection" in s.domains):
        space.domains = [d for d in space.domains if d.name != "protection"]
    dec_client = (
        client
        if client is not None
        else build_decision_client(
            s.decision_backend,
            model=s.decision_model
            or (
                s.d3_model
                if s.decision_backend in ("auto", "hosted_d3", "d3")
                else None
            ),
            url=s.decision_url or s.d3_url,
            local_url=s.d3_local_url,
            router_url=s.router_url,
        )
    )
    extra: dict[str, Any] = {
        "d3_stage_bo": D3StageBOProposer(
            counted,
            space,
            evidence,
            client=dec_client,
            domain_labels=list(s.domains or ()),
            rng=random.Random(s.seed + 3),
            max_evaluations=s.budget or 64,
        ),
    }
    orch = RSIOrchestrator(
        intent=intent,
        workdir=workdir,
        inventory=inventory,
        evidence=evidence,
        diagnoser=OutcomeStatsDiagnoser(),
        evaluator=StatisticalReplayEvaluator(
            backend,
            seed=s.seed,
            complexity_penalty=s.complexity_penalty if s.prune else 0.0,
        ),
        actuator=ACTUATORS[s.actuator](s),
        registry=build_registry(extra),
        validator=CandidateValidator((real_schema_errors,)),
    )
    orch.telemetry = {
        "backend": counted,
        "d3": extra["d3_stage_bo"],
        "d3_enabled": bool(dec_client.available()),
        "search": "d3_stage_bo",
    }  # type: ignore[attr-defined]
    if adopt:
        _adopt_existing_config(orch, s.domains, s)
    _attach_plugins(orch, extra, counted, space, workdir, s)
    if s.live_canary:
        from recipe_lab.rsi.live.canary import LiveCanaryEvaluator, ScopedCanary
        from recipe_lab.rsi.live.renderer import CANARY_RECIPE, RECIPE_NAME

        def _apply_canary(
            doc: dict[str, Any], pct: float, *, base_document: dict | None = None
        ) -> None:
            if failed := orch._deploy(
                doc, mode="canary", percent=pct, base_document=base_document
            ):
                raise NotDeployed(f"the Router did not take the canary: {failed}")

        def _restore_active(doc: dict[str, Any]) -> None:
            active = orch.versions.get_active()
            if active is not None and active.traffic_mode == "canary":
                parent = (
                    orch.versions.get(active.parent_id) if active.parent_id else None
                )
                failed = orch._deploy(
                    doc,
                    mode="canary",
                    percent=active.traffic_percent,
                    base_document=parent.document if parent is not None else None,
                )
            else:
                failed = orch._deploy(doc, mode="full", percent=100)
            if failed:
                raise NotDeployed(f"the canary is still live, not restored: {failed}")

        tick = getattr(s, "_canary_tick", None) or (lambda: None)
        orch.evaluator = LiveCanaryEvaluator(
            orch.evaluator,
            ScopedCanary(
                apply=_restore_active,
                apply_canary=_apply_canary,
                restore=_restore_active,
                base_recipe=RECIPE_NAME,
                canary_recipe=CANARY_RECIPE,
                records=evidence.records,
                tick=tick,
                min_n=s.canary_min_n,
                timeout_s=s.canary_timeout_s,
                poll_s=s.canary_poll_s,
            ),
        )
    return orch


def _adopt_existing_config(
    orch: RSIOrchestrator,
    domains: list[str] | None = None,
    settings: LiveSettings | None = None,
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
            covered,
            orch.inventory.snapshot(orch.intent).eligible(
                orch.intent.redlines.never_route
            ),
            rate=settings.explore_rate,
            max_cost=settings.explore_max_cost,
            capture=settings.capture_answers,
        )
    v.document, v.config_digest = covered, _stable_digest(covered)
    if covered != current and (
        failed := orch._deploy(covered, mode="full", percent=100)
    ):
        # going on without a version would bootstrap over the operator's recipe
        raise NotDeployed(f"the Router did not take its own recipe: {failed}")
    orch.versions.put(v, activate=True)
    orch.ledger.append(
        "version.adopted" if current.get("recipes") else "version.bootstrap",
        {"version_id": v.id, "config_digest": v.config_digest},
    )

"""RSI domain objects (IntentSpec, Findings, Candidates, Versions, …)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from recipe_lab.rsi.docpath import parse_path

API_VERSION = "rsi/v1alpha1"


class AutonomyMode(str, Enum):
    OBSERVE = "observe"
    PROPOSE = "propose"
    SHADOW = "shadow"
    CANARY = "canary"
    AUTO = "auto"


class VerdictResult(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"


class VerdictTier(str, Enum):
    VALIDATE = "validate"
    REPLAY = "replay"
    SHADOW = "shadow"
    LIVE = "live"
    CANARY = "canary"


def _stable_digest(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _check_lock(rule: Any) -> None:
    """Raise ValueError for a ``never_change`` entry that could protect nothing."""
    if not isinstance(rule, str) or not rule or rule != rule.strip():
        raise ValueError(f"never_change path {rule!r} is not a valid path")
    try:
        segments = parse_path(rule[:-2] if rule.endswith(".*") else rule)
    except ValueError as exc:
        raise ValueError(f"never_change path {rule!r} is not valid: {exc}") from exc
    for key, sel in segments:
        value = sel[1] if isinstance(sel, tuple) else sel
        if "*" in key or value == "*":
            raise ValueError(
                f"never_change path {rule!r}: only a trailing .* is supported"
            )
        if not key or "[" in key or "]" in key or value == "":
            raise ValueError(f"never_change path {rule!r} is not valid")


@dataclass
class Redlines:
    never_route: list[str] = field(default_factory=list)
    never_change: list[str] = field(default_factory=list)
    require_human: list[str] = field(default_factory=list)
    persist_raw_request_text: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.never_change, (list, tuple)):
            raise ValueError("never_change must be a list of paths")
        self.never_change = list(self.never_change)
        for rule in self.never_change:
            _check_lock(rule)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> Redlines:
        data = data or {}
        policy = data.get("data_policy") or {}
        return cls(
            never_route=list(data.get("never_route") or []),
            never_change=data.get("never_change") or [],
            require_human=list(data.get("require_human") or []),
            persist_raw_request_text=bool(
                policy.get("persist_raw_request_text", False)
            ),
        )


@dataclass
class GraduationRequirements:
    require_shadow_days: int = 3
    require_canary_successes: int = 3
    max_rollback_rate_7d: float = 0.2

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> GraduationRequirements:
        data = data or {}
        return cls(
            require_shadow_days=int(data.get("require_shadow_days", 3)),
            require_canary_successes=int(data.get("require_canary_successes", 3)),
            max_rollback_rate_7d=float(data.get("max_rollback_rate_7d", 0.2)),
        )


@dataclass
class ScheduleConfig:
    diagnose_every: str = "1h"
    propose_every: str = "6h"
    max_promotions_per_day: int = 4

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> ScheduleConfig:
        data = data or {}
        return cls(
            diagnose_every=str(data.get("diagnose_every", "1h")),
            propose_every=str(data.get("propose_every", "6h")),
            max_promotions_per_day=int(data.get("max_promotions_per_day", 4)),
        )


@dataclass
class ShortLoopConfig:
    enabled: bool = True
    strategy: str = "routing_sampling"
    candidate_set: str = "decision"
    default_adaptation_mode: str = "observe"
    experience_half_life_hours: int = 72
    seed_import_mode: str = "approved_async"

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> ShortLoopConfig:
        data = data or {}
        experience = data.get("experience") or {}
        decay = experience.get("decay") or {}
        seed = experience.get("seed_import") or {}
        return cls(
            enabled=bool(data.get("enabled", True)),
            strategy=str(data.get("strategy", "routing_sampling")),
            candidate_set=str(data.get("candidate_set", "decision")),
            default_adaptation_mode=str(data.get("default_adaptation_mode", "observe")),
            experience_half_life_hours=int(decay.get("half_life_hours", 72)),
            seed_import_mode=str(seed.get("mode", "approved_async")),
        )


@dataclass
class LongLoopConfig:
    enabled: bool = True
    proposers: list[str] = field(default_factory=lambda: ["d3_stage_bo"])
    max_candidates_per_round: int = 32
    topology_enabled: bool = True
    # Bounded numeric parameters the long loop may tune on every decision:
    # [{"param": "selection.margin", "lo": -0.3, "hi": 0.5, "init": 0.0}]
    tunables: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> LongLoopConfig:
        data = data or {}
        proposers = list(data.get("proposers") or ["d3_stage_bo"])
        return cls(
            enabled=bool(data.get("enabled", True)),
            proposers=proposers,
            max_candidates_per_round=int(data.get("max_candidates_per_round", 32)),
            topology_enabled=bool(data.get("topology_enabled", True))
            or ("topology" in proposers),
            tunables=[dict(t) for t in (data.get("tunables") or [])],
        )


@dataclass
class ProviderRef:
    name: str
    base_url: str
    discovery: str = "openai_models"

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ProviderRef:
        return cls(
            name=str(data["name"]),
            base_url=str(data["base_url"]),
            discovery=str(data.get("discovery", "openai_models")),
        )


@dataclass
class IntentSpec:
    """Human/control intent document. Most fields are defaultable."""

    name: str = "default"
    profile: str = "quality_then_cost"
    providers: list[ProviderRef] = field(default_factory=list)
    models: list[dict[str, Any]] = field(default_factory=list)
    redlines: Redlines = field(default_factory=Redlines)
    autonomy: AutonomyMode = AutonomyMode.SHADOW
    graduation: GraduationRequirements = field(default_factory=GraduationRequirements)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    short_loop: ShortLoopConfig = field(default_factory=ShortLoopConfig)
    long_loop: LongLoopConfig = field(default_factory=LongLoopConfig)
    objectives: dict[str, Any] = field(default_factory=dict)
    constraints: dict[str, Any] = field(default_factory=dict)
    evaluation: dict[str, Any] = field(default_factory=dict)
    runtime_bindings: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> IntentSpec:
        spec = data.get("spec") if "spec" in data else data
        meta = data.get("metadata") or {}
        inventory = spec.get("inventory") or {}
        autonomy_block = spec.get("autonomy") or {}
        mode = autonomy_block.get("mode", AutonomyMode.SHADOW.value)
        providers = [
            ProviderRef.from_mapping(p) for p in (inventory.get("providers") or [])
        ]
        return cls(
            name=str(meta.get("name") or spec.get("name") or "default"),
            profile=str(spec.get("profile", "quality_then_cost")),
            providers=providers,
            models=list(inventory.get("models") or []),
            redlines=Redlines.from_mapping(spec.get("redlines")),
            autonomy=AutonomyMode(str(mode)),
            graduation=GraduationRequirements.from_mapping(
                autonomy_block.get("graduation")
            ),
            schedule=ScheduleConfig.from_mapping(autonomy_block.get("schedule")),
            short_loop=ShortLoopConfig.from_mapping(spec.get("short_loop")),
            long_loop=LongLoopConfig.from_mapping(spec.get("long_loop")),
            objectives=dict(spec.get("objectives") or {}),
            constraints=dict(spec.get("constraints") or {}),
            evaluation=dict(spec.get("evaluation") or {}),
            runtime_bindings=dict(spec.get("runtime_bindings") or {}),
            raw=dict(data),
        )

    @classmethod
    def from_preset(
        cls,
        preset: str = "balanced",
        *,
        name: str | None = None,
        models: list[dict[str, Any]] | list[str] | None = None,
        min_quality: float | None = None,
        max_cost_per_1k: float | None = None,
        max_p95_ms: float | None = None,
        max_error_rate: float | None = None,
        non_inferior_delta: float | None = None,
        proposers: list[str] | None = None,
        autonomy_mode: str = "auto",
        runtime_bindings: Mapping[str, Any] | None = None,
    ) -> IntentSpec:
        """Minimal preset builder: pick one profile and optional hard caps."""
        alias = {
            "省钱优先": "cost_saver",
            "均衡": "balanced",
            "质量优先": "quality_first",
            "低延迟优先": "latency_first",
        }
        profile = alias.get(str(preset), str(preset))
        inv_models: list[dict[str, Any]] = []
        for m in models or []:
            inv_models.append({"name": m} if isinstance(m, str) else dict(m))
        constraints: dict[str, Any] = {}
        q_blk: dict[str, Any] = {}
        if min_quality is not None:
            q_blk["min_quality"] = float(min_quality)
        if non_inferior_delta is not None:
            q_blk["non_inferior_delta"] = float(non_inferior_delta)
        if q_blk:
            constraints["quality"] = q_blk
        if max_cost_per_1k is not None:
            constraints["cost"] = {
                "max_cost_per_1k": float(max_cost_per_1k),
                "max_cost": float(max_cost_per_1k) / 1000.0,
            }
        if max_p95_ms is not None:
            constraints["latency"] = {"max_p95_ms": float(max_p95_ms)}
        if max_error_rate is not None:
            constraints["reliability"] = {"max_error_rate": float(max_error_rate)}
        return cls.from_mapping(
            {
                "apiVersion": API_VERSION,
                "kind": "IntentSpec",
                "metadata": {"name": name or f"rsi-{profile}"},
                "spec": {
                    "profile": profile,
                    "inventory": {"models": inv_models},
                    "autonomy": {
                        "mode": autonomy_mode,
                        "graduation": {
                            "require_shadow_days": 0,
                            "require_canary_successes": 0,
                            "max_rollback_rate_7d": 1.0,
                        },
                        "schedule": {"max_promotions_per_day": 99},
                    },
                    "long_loop": {
                        "enabled": True,
                        "proposers": list(proposers or ["d3_stage_bo"]),
                        "topology_enabled": True,
                    },
                    "constraints": constraints,
                    "runtime_bindings": dict(runtime_bindings or {}),
                },
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "apiVersion": API_VERSION,
            "kind": "IntentSpec",
            "metadata": {"name": self.name},
            "spec": {
                "profile": self.profile,
                "inventory": {
                    "providers": [asdict(p) for p in self.providers],
                    "models": self.models,
                },
                "redlines": {
                    "never_route": self.redlines.never_route,
                    "never_change": self.redlines.never_change,
                    "require_human": self.redlines.require_human,
                    "data_policy": {
                        "persist_raw_request_text": self.redlines.persist_raw_request_text
                    },
                },
                "autonomy": {
                    "mode": self.autonomy.value,
                    "graduation": asdict(self.graduation),
                    "schedule": asdict(self.schedule),
                },
                "short_loop": {
                    "enabled": self.short_loop.enabled,
                    "strategy": self.short_loop.strategy,
                    "candidate_set": self.short_loop.candidate_set,
                    "default_adaptation_mode": self.short_loop.default_adaptation_mode,
                    "experience": {
                        "decay": {
                            "half_life_hours": self.short_loop.experience_half_life_hours
                        },
                        "seed_import": {"mode": self.short_loop.seed_import_mode},
                    },
                },
                "long_loop": {
                    "enabled": self.long_loop.enabled,
                    "proposers": self.long_loop.proposers,
                    "max_candidates_per_round": self.long_loop.max_candidates_per_round,
                    "topology_enabled": self.long_loop.topology_enabled,
                    "tunables": self.long_loop.tunables,
                },
                "objectives": self.objectives,
                "constraints": self.constraints,
                "evaluation": self.evaluation,
                "runtime_bindings": self.runtime_bindings,
            },
        }


@dataclass
class InventorySnapshot:
    models: list[str]
    providers: list[dict[str, Any]] = field(default_factory=list)
    cost_order: list[str] = field(default_factory=list)

    def digest(self) -> str:
        return _stable_digest(
            {
                "models": self.models,
                "providers": self.providers,
                "cost_order": self.cost_order or self.models,
            }
        )

    def eligible(self, never_route: Sequence[str]) -> list[str]:
        blocked = set(never_route)
        return [m for m in self.models if m not in blocked]


@dataclass
class ResolvedGoal:
    intent_name: str
    profile: str
    autonomy: AutonomyMode
    constraints: dict[str, Any]
    objectives: dict[str, Any]
    inventory_digest: str
    non_inferior_delta: float = 0.01
    max_error_rate: float = 0.02
    canary_traffic_percent: float = 5.0
    canary_soak_minutes: int = 60
    min_quality: float | None = None
    digest: str = ""

    def compute_digest(self) -> str:
        payload = {
            "intent_name": self.intent_name,
            "profile": self.profile,
            "autonomy": self.autonomy.value,
            "constraints": self.constraints,
            "objectives": self.objectives,
            "inventory_digest": self.inventory_digest,
            "non_inferior_delta": self.non_inferior_delta,
            "max_error_rate": self.max_error_rate,
            "canary_traffic_percent": self.canary_traffic_percent,
            "canary_soak_minutes": self.canary_soak_minutes,
            "min_quality": self.min_quality,
        }
        self.digest = _stable_digest(payload)
        return self.digest


@dataclass
class Finding:
    id: str
    class_name: str
    severity: str
    scope: dict[str, Any] = field(default_factory=dict)
    support: int = 1
    evidence_refs: list[str] = field(default_factory=list)
    recommended_proposer: str = "fast"
    handoff: bool = False
    metric_delta: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "apiVersion": API_VERSION,
            "kind": "Finding",
            "id": self.id,
            "class": self.class_name,
            "severity": self.severity,
            "scope": self.scope,
            "support": self.support,
            "evidence_refs": self.evidence_refs,
            "recommended_proposer": self.recommended_proposer,
            "handoff": self.handoff,
            "metric_delta": self.metric_delta,
        }


@dataclass
class CandidateSite:
    path: str
    from_value: Any
    to_value: Any


@dataclass
class Candidate:
    id: str
    parent_version: str
    proposer: str
    change_summary: str
    sites: list[CandidateSite] = field(default_factory=list)
    document: dict[str, Any] = field(default_factory=dict)
    finding_refs: list[str] = field(default_factory=list)
    dataset_hash: str = ""
    config_digest: str = ""
    validation: dict[str, str] = field(
        default_factory=lambda: {"schema": "pending", "router_validate": "pending"}
    )

    def compute_digest(self) -> str:
        self.config_digest = _stable_digest(
            {
                "parent": self.parent_version,
                "proposer": self.proposer,
                "sites": [
                    {"path": s.path, "from": s.from_value, "to": s.to_value}
                    for s in self.sites
                ],
                "document": self.document,
            }
        )
        return self.config_digest

    def to_dict(self) -> dict[str, Any]:
        return {
            "apiVersion": API_VERSION,
            "kind": "Candidate",
            "id": self.id,
            "parent_version": self.parent_version,
            "proposer": self.proposer,
            "change_summary": self.change_summary,
            "sites": [
                {"path": s.path, "from": s.from_value, "to": s.to_value}
                for s in self.sites
            ],
            "document": self.document,
            "provenance": {
                "finding_refs": self.finding_refs,
                "dataset_hash": self.dataset_hash,
            },
            "config_digest": self.config_digest,
            "validation": self.validation,
        }


@dataclass
class Verdict:
    id: str
    candidate_id: str
    tier: str
    result: VerdictResult
    metrics: dict[str, float] = field(default_factory=dict)
    baseline_version: str = ""
    gate_bundle_digest: str = ""
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "Verdict",
            "id": self.id,
            "candidate_id": self.candidate_id,
            "tier": self.tier,
            "result": self.result.value,
            "metrics": self.metrics,
            "baseline_version": self.baseline_version,
            "gate_bundle_digest": self.gate_bundle_digest,
            "detail": self.detail,
        }


@dataclass
class Version:
    id: str
    parent_id: str | None
    candidate_id: str | None
    verdict_ids: list[str]
    config_digest: str
    resolved_goal_digest: str
    document: dict[str, Any]
    traffic_mode: str = "full"
    traffic_percent: float = 100.0
    rollback_target: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "Version",
            "id": self.id,
            "parent_id": self.parent_id,
            "candidate_id": self.candidate_id,
            "verdict_ids": self.verdict_ids,
            "config_digest": self.config_digest,
            "resolved_goal_digest": self.resolved_goal_digest,
            "document": self.document,
            "traffic": {"mode": self.traffic_mode, "percent": self.traffic_percent},
            "rollback_target": self.rollback_target,
        }


@dataclass
class EvidenceBundle:
    window: str
    items: list[dict[str, Any]] = field(default_factory=list)
    # one per served record with a status, graded or not: model, domain, error
    errors: list[dict[str, Any]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.items)


@dataclass(frozen=True)
class CaseResult:
    """One replayed case under one recipe document (paired by ``case_id``)."""

    case_id: str
    correct: float
    cost: float = 0.0
    latency_ms: float = 0.0
    model: str = ""
    group: str = ""
    error: float = 0.0  # 1 when the request failed, a rate when estimated


@dataclass
class LedgerEvent:
    id: str
    kind: str
    payload: dict[str, Any]
    ts: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "payload": self.payload,
            "ts": self.ts,
        }


@dataclass
class IterationResult:
    findings: list[Finding] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)
    verdicts: list[Verdict] = field(default_factory=list)
    picked: Candidate | None = None
    promotion: dict[str, Any] | None = None
    status: str = "ok"
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "detail": self.detail,
            "findings": [f.to_dict() for f in self.findings],
            "candidates": [c.to_dict() for c in self.candidates],
            "verdicts": [v.to_dict() for v in self.verdicts],
            "picked": None if self.picked is None else self.picked.to_dict(),
            "promotion": self.promotion,
        }


def path_matches_never_change(path: str, never_change: Sequence[str]) -> bool:
    for rule in never_change:
        if not rule:
            continue
        if rule.endswith(".*"):
            prefix = rule[:-2]
            if path.startswith(prefix):
                return True
        elif path == rule or path.startswith(rule + ".") or path.startswith(rule + "["):
            return True
    return False


def filter_sites_by_redlines(
    sites: Sequence[CandidateSite], never_change: Sequence[str]
) -> list[CandidateSite]:
    return [s for s in sites if not path_matches_never_change(s.path, never_change)]

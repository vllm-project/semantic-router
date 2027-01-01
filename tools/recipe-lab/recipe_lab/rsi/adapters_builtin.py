"""Built-in in-process adapters used for unit tests and local RSI runs."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

from recipe_lab.rsi.curriculum import recommend_proposer, score_finding
from recipe_lab.rsi.ids import new_id
from recipe_lab.rsi.models import (
    Candidate,
    EvidenceBundle,
    Finding,
    IntentSpec,
    InventorySnapshot,
    ResolvedGoal,
    Verdict,
    VerdictResult,
    Version,
)
from recipe_lab.rsi.mutate import apply_sites

# Re-export for callers that historically imported apply_sites here.
__all__ = [
    "HeuristicDiagnoser",
    "MemoryActuator",
    "MemoryEvidence",
    "PassThroughEvaluator",
    "StaticInventory",
    "apply_sites",
    "redact_forbidden_models",
]


class StaticInventory:
    def __init__(self, models: list[str] | None = None) -> None:
        self._models = list(models or [])

    def snapshot(self, intent: IntentSpec) -> InventorySnapshot:
        models = list(self._models)
        if not models:
            models = [str(m.get("name") or m) for m in intent.models]
        if not models and intent.providers:
            # Placeholder discovery: derive synthetic names from provider until live discovery.
            models = [f"{p.name}/model" for p in intent.providers]
        cost_order = list(models)
        return InventorySnapshot(
            models=models,
            providers=[
                {"name": p.name, "base_url": p.base_url} for p in intent.providers
            ],
            cost_order=cost_order,
        )


class MemoryEvidence:
    def __init__(self, items: list[dict[str, Any]] | None = None) -> None:
        self.items = list(items or [])

    def query(self, window: str, goal: ResolvedGoal) -> EvidenceBundle:
        return EvidenceBundle(window=window, items=list(self.items))


class HeuristicDiagnoser:
    """Lightweight diagnoser when recipe-lab attribute inputs are unavailable."""

    def diagnose(
        self,
        bundle: EvidenceBundle,
        goal: ResolvedGoal,
        version: Version,
    ) -> list[Finding]:
        counts: dict[str, int] = {}
        for item in bundle.items:
            kind = str(
                item.get("outcome")
                or item.get("verdict")
                or item.get("class")
                or "unknown"
            )
            counts[kind] = counts.get(kind, 0) + 1

        findings: list[Finding] = []
        mapping = {
            "overprovisioned": ("medium", "modelrefs_ladder"),
            "underpowered": ("high", "modelrefs_ladder"),
            "failed": ("high", "modelrefs_ladder"),
            "E1_signal": ("high", "threshold"),
            "decision_mismatch": ("high", "rule"),
            "E2_policy": ("high", "rule"),
            "session.lane_flap": ("high", "session_policy"),
            "session.tool_loop_interrupted": ("critical", "session_policy"),
        }
        for class_name, support in counts.items():
            if class_name in ("good_fit", "correct", "unknown"):
                continue
            severity, proposer = mapping.get(
                class_name, ("medium", recommend_proposer(class_name))
            )
            handoff = class_name in set(
                getattr(goal, "constraints", {}).get("require_human_classes", []) or []
            )
            findings.append(
                Finding(
                    id=new_id("fnd"),
                    class_name=class_name,
                    severity=severity,
                    scope={"recipe": "rsi_bootstrap", "decision": "default"},
                    support=support,
                    evidence_refs=[f"evidence:{window}" for window in (bundle.window,)],
                    recommended_proposer=proposer,
                    handoff=handoff,
                )
            )
        findings.sort(key=score_finding, reverse=True)
        return findings


class MemoryActuator:
    def __init__(self) -> None:
        self._config: dict[str, Any] = {}
        self.apply_calls: list[dict[str, Any]] = []
        self.rollback_calls: list[str] = []

    def apply(
        self,
        document: dict,
        *,
        mode: str = "full",
        traffic_percent: float = 100.0,
        base_document: dict | None = None,
    ) -> dict:
        del base_document
        self._config = copy.deepcopy(document)
        rec = {
            "mode": mode,
            "traffic_percent": traffic_percent,
            "digest": str(document.get("metadata", {})),
        }
        self.apply_calls.append(rec)
        return {"status": "applied", **rec}

    def rollback(self, version_id: str) -> dict:
        self.rollback_calls.append(version_id)
        return {"status": "rolled_back", "version_id": version_id}

    def current_config(self) -> dict:
        return copy.deepcopy(self._config)


class PassThroughEvaluator:
    """Marks validate+replay PASS unless candidate validation already failed."""

    def evaluate(
        self,
        candidate: Candidate,
        tiers: Sequence[str],
        baseline: Version,
        goal: ResolvedGoal,
    ) -> list[Verdict]:
        out: list[Verdict] = []
        failed = (
            candidate.validation.get("schema") == "fail"
            or candidate.validation.get("router_validate") == "fail"
        )
        for tier in tiers:
            result = VerdictResult.FAIL if failed else VerdictResult.PASS
            metrics = {
                "quality": 0.9 if not failed else 0.1,
                "cost": 0.05,
                "error_rate": 0.01 if not failed else 0.2,
                "p95_ms": 800.0,
                "switch_rate": 0.02,
            }
            # Prefer cheaper candidates slightly for ranking demos.
            if (
                "demote" in candidate.change_summary.lower()
                or "ladder" in candidate.proposer
            ):
                metrics["cost"] = 0.03
                metrics["strong_share"] = 0.2
            else:
                metrics["strong_share"] = 0.5
            out.append(
                Verdict(
                    id=new_id("vdt"),
                    candidate_id=candidate.id,
                    tier=tier,
                    result=result,
                    metrics=metrics,
                    baseline_version=baseline.id,
                )
            )
        return out


def redact_forbidden_models(
    document: dict[str, Any], never_route: Sequence[str]
) -> dict[str, Any]:
    blocked = set(never_route)
    doc = copy.deepcopy(document)
    for recipe in doc.get("recipes") or []:
        for decision in recipe.get("decisions") or []:
            refs = decision.get("modelRefs") or []
            kept = []
            for ref in refs:
                name = ref.get("model") if isinstance(ref, dict) else str(ref)
                if name not in blocked:
                    kept.append(ref)
            decision["modelRefs"] = kept
    return doc

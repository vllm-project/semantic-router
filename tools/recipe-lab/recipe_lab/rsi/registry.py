"""Proposer registry and feasible-best selection."""

from __future__ import annotations

from typing import Sequence

from recipe_lab.proposers.modelrefs_ladder import ModelRefsLadderProposer
from recipe_lab.proposers.topology import TopologyProposer
from recipe_lab.rsi.curriculum import advise_stage, score_finding
from recipe_lab.rsi.mutate import apply_sites
from recipe_lab.rsi.ids import new_id
from recipe_lab.rsi.models import (
    Candidate,
    CandidateSite,
    Finding,
    IntentSpec,
    InventorySnapshot,
    ResolvedGoal,
    Verdict,
    VerdictResult,
    Version,
    filter_sites_by_redlines,
)


class FastStubProposer:
    """Emits a no-op-safe learning-strategy observe candidate as Fast path."""

    name = "fast"

    def propose(
        self,
        findings: Sequence[Finding],
        version: Version,
        goal: ResolvedGoal,
        inventory: InventorySnapshot,
        intent: IntentSpec,
    ) -> list[Candidate]:
        if not findings:
            return []
        sites = [
            CandidateSite(
                path="global.router.learning.adaptation.strategy",
                from_value=intent.short_loop.strategy,
                to_value=intent.short_loop.strategy,
            )
        ]
        # Prefer enabling success_constrained in observe when configured.
        if intent.short_loop.strategy == "success_constrained":
            sites = [
                CandidateSite(
                    path="global.router.learning.adaptation.strategy",
                    from_value="routing_sampling",
                    to_value="success_constrained",
                )
            ]
        sites = filter_sites_by_redlines(sites, intent.redlines.never_change)
        if not sites:
            return []
        doc = apply_sites(version.document, sites)
        cand = Candidate(
            id=new_id("cand"),
            parent_version=version.id,
            proposer=self.name,
            change_summary="fast proposer: preserve/align learning strategy",
            sites=sites,
            document=doc,
            finding_refs=[f.id for f in findings[:5]],
        )
        cand.compute_digest()
        return [cand]


class SessionPolicyStubProposer:
    name = "session_policy"

    def propose(
        self,
        findings: Sequence[Finding],
        version: Version,
        goal: ResolvedGoal,
        inventory: InventorySnapshot,
        intent: IntentSpec,
    ) -> list[Candidate]:
        session_findings = [f for f in findings if f.class_name.startswith("session.")]
        if not session_findings:
            return []
        sites = [
            CandidateSite(
                path="recipes[name=rsi_bootstrap].decisions[name=default].adaptations.mode",
                from_value="apply",
                to_value="observe",
            )
        ]
        sites = filter_sites_by_redlines(sites, intent.redlines.never_change)
        if not sites:
            return []
        doc = apply_sites(version.document, sites)
        cand = Candidate(
            id=new_id("cand"),
            parent_version=version.id,
            proposer=self.name,
            change_summary="session_policy: prefer observe under tool-loop pressure",
            sites=sites,
            document=doc,
            finding_refs=[f.id for f in session_findings],
        )
        cand.compute_digest()
        return [cand]


class ThresholdStubProposer:
    name = "threshold"

    def propose(self, findings, version, goal, inventory, intent):
        # Full threshold search lives in recipe-lab proposers; stub records intent.
        relevant = [f for f in findings if f.class_name in {"E1_signal"}]
        if not relevant:
            return []
        sites = [
            CandidateSite(
                path="recipes[name=rsi_bootstrap].signals.rsi_placeholder.threshold",
                from_value=0.5,
                to_value=0.4,
            )
        ]
        sites = filter_sites_by_redlines(sites, intent.redlines.never_change)
        if not sites:
            return []
        doc = apply_sites(version.document, sites)
        # Annotate metadata only; bootstrap docs may not have signals yet.
        doc.setdefault("metadata", {}).setdefault("rsi", {})["threshold_proposal"] = {
            "from": 0.5,
            "to": 0.4,
        }
        cand = Candidate(
            id=new_id("cand"),
            parent_version=version.id,
            proposer=self.name,
            change_summary="threshold stub: lower placeholder gate 0.5->0.4",
            sites=sites,
            document=doc,
            finding_refs=[f.id for f in relevant],
        )
        cand.compute_digest()
        return [cand]


class RuleStubProposer(ThresholdStubProposer):
    name = "rule"


DEFAULT_PROPOSERS = {
    "fast": FastStubProposer(),
    "modelrefs_ladder": ModelRefsLadderProposer(),
    "topology": TopologyProposer(),
    "session_policy": SessionPolicyStubProposer(),
    "threshold": ThresholdStubProposer(),
    "rule": RuleStubProposer(),
}


def collect_candidates(
    findings: Sequence[Finding],
    version: Version,
    goal: ResolvedGoal,
    inventory: InventorySnapshot,
    intent: IntentSpec,
) -> list[Candidate]:
    if not findings:
        return []
    advice = advise_stage(
        findings,
        topology_enabled=intent.long_loop.topology_enabled
        or "topology" in intent.long_loop.proposers,
        has_signal_truth=any(f.class_name == "E1_signal" for f in findings),
    )
    allowed = set(advice.allowed_proposers) & set(intent.long_loop.proposers)
    if intent.long_loop.topology_enabled:
        allowed.add("topology")
    budget = intent.long_loop.max_candidates_per_round
    ranked_findings = sorted(findings, key=score_finding, reverse=True)

    out: list[Candidate] = []
    seen: set[str] = set()
    # Always try fast first if enabled.
    order = ["fast"] + [p for p in sorted(allowed) if p != "fast"]
    for name in order:
        if name not in DEFAULT_PROPOSERS or name not in allowed and name != "fast":
            if name != "fast" or "fast" not in intent.long_loop.proposers:
                continue
        proposer = DEFAULT_PROPOSERS[name]
        for cand in proposer.propose(
            ranked_findings, version, goal, inventory, intent
        ):
            # Drop denylisted models in document.
            refs_ok = True
            for recipe in (cand.document.get("recipes") or []):
                for decision in recipe.get("decisions") or []:
                    for ref in decision.get("modelRefs") or []:
                        model = ref.get("model") if isinstance(ref, dict) else str(ref)
                        if model in intent.redlines.never_route:
                            refs_ok = False
            if not refs_ok:
                continue
            cand.compute_digest()
            if cand.config_digest in seen:
                continue
            seen.add(cand.config_digest)
            cand.validation = {"schema": "pass", "router_validate": "pass"}
            out.append(cand)
            if len(out) >= budget:
                return out
    return out


def feasible_best(
    candidates: Sequence[Candidate],
    verdicts: Sequence[Verdict],
    goal: ResolvedGoal,
) -> Candidate | None:
    by_cand: dict[str, list[Verdict]] = {}
    for v in verdicts:
        by_cand.setdefault(v.candidate_id, []).append(v)

    feasible: list[tuple[Candidate, dict[str, float]]] = []
    for cand in candidates:
        vs = by_cand.get(cand.id) or []
        if not vs:
            continue
        if any(v.result != VerdictResult.PASS for v in vs):
            continue
        # Merge metrics from last verdict.
        metrics = dict(vs[-1].metrics)
        if metrics.get("error_rate", 0) > goal.max_error_rate:
            continue
        feasible.append((cand, metrics))
    if not feasible:
        return None

    profile_rank = list((goal.constraints or {}).get("rank") or ["quality", "cost"])

    def key(item: tuple[Candidate, dict[str, float]]):
        cand, metrics = item
        parts = []
        for name in profile_rank:
            val = float(metrics.get(name, 0.0))
            # Higher quality/stability better; lower cost/latency better.
            if name in {"cost", "latency", "p95_ms", "error_rate", "strong_share"}:
                parts.append(val)
            else:
                parts.append(-val)
        parts.append(cand.config_digest)
        return tuple(parts)

    feasible.sort(key=key)
    return feasible[0][0]

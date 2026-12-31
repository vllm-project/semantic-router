"""Proposer registry and feasible-best selection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from recipe_lab.proposers.modelrefs_ladder import ModelRefsLadderProposer
from recipe_lab.proposers.topology import TopologyProposer
from recipe_lab.rsi.curriculum import advise_stage, score_finding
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
from recipe_lab.rsi.mutate import apply_sites
from recipe_lab.rsi.ports import ProposePort
from recipe_lab.rsi.validate import CandidateValidator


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


def default_registry() -> dict[str, ProposePort]:
    """Proposers with no external dependencies. Evidence/backend-bound proposers
    (d3_stage_bo, d3_items, prune) are added by ``build_registry``."""
    return {
        "fast": FastStubProposer(),
        "modelrefs_ladder": ModelRefsLadderProposer(),
        "topology": TopologyProposer(),
        "session_policy": SessionPolicyStubProposer(),
        "threshold": ThresholdStubProposer(),
        "rule": RuleStubProposer(),
    }


def build_registry(
    extra: Mapping[str, ProposePort] | None = None,
) -> dict[str, ProposePort]:
    reg = default_registry()
    reg.update(extra or {})
    return reg


# Backward-compatible alias for callers that imported the module constant.
DEFAULT_PROPOSERS = default_registry()


def collect_candidates(
    findings: Sequence[Finding],
    version: Version,
    goal: ResolvedGoal,
    inventory: InventorySnapshot,
    intent: IntentSpec,
    registry: Mapping[str, ProposePort] | None = None,
    validator: CandidateValidator | None = None,
) -> list[Candidate]:
    if not findings:
        return []
    registry = DEFAULT_PROPOSERS if registry is None else registry
    validator = validator or CandidateValidator()
    advice = advise_stage(
        findings,
        topology_enabled=intent.long_loop.topology_enabled
        or "topology" in intent.long_loop.proposers,
        has_signal_truth=any(f.class_name == "E1_signal" for f in findings),
    )
    allowed = set(advice.allowed_proposers) & set(intent.long_loop.proposers)
    # Proposers that declare ``ungated`` are not limited by the hand-written
    # stage curriculum: they decide from evidence what is worth changing.
    allowed |= {
        n
        for n in intent.long_loop.proposers
        if getattr(registry.get(n), "ungated", False)
    }
    if intent.long_loop.topology_enabled:
        allowed.add("topology")
    budget = intent.long_loop.max_candidates_per_round
    ranked_findings = sorted(findings, key=score_finding, reverse=True)

    out: list[Candidate] = []
    seen: set[str] = set()
    # Fast first when enabled, then the rest in a stable order.
    order = (["fast"] if "fast" in intent.long_loop.proposers else []) + [
        p for p in sorted(allowed) if p != "fast"
    ]
    for name in order:
        proposer = registry.get(name)
        if proposer is None:
            continue
        for cand in proposer.propose(ranked_findings, version, goal, inventory, intent):
            cand.compute_digest()
            if cand.config_digest in seen:
                continue
            ok, why = validator.validate(cand, intent, parent=version.document)
            cand.validation = {
                "schema": "pass" if ok else "fail",
                "router_validate": "pass" if ok else "fail",
                "reason": why,
            }
            if not ok:
                continue
            seen.add(cand.config_digest)
            out.append(cand)
            if len(out) >= budget:
                return out
    return out


def measured_pass(verdicts: Sequence[Verdict], candidate_id: str) -> Verdict | None:
    """The candidate's latest PASS on a tier that ran it on traffic, with what it
    measured. A validate PASS checks only the document's shape."""
    passes = [
        v
        for v in verdicts
        if v.candidate_id == candidate_id
        and v.result == VerdictResult.PASS
        and v.tier != "validate"
        and v.metrics
    ]
    return passes[-1] if passes else None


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
        # INCONCLUSIVE means "could not tell": it must not block a candidate that
        # already has a PASS on another tier. Only FAIL rejects.
        if any(v.result == VerdictResult.FAIL for v in vs):
            continue
        passed = [v for v in vs if v.result == VerdictResult.PASS]
        # a candidate is feasible on what a data tier measured, never on its
        # validate PASS alone, which would leave every metric unchecked
        measured = measured_pass(vs, cand.id)
        if measured is None:
            continue
        metrics = dict(measured.metrics)
        # the worst error rate any tier measured, an INCONCLUSIVE one too,
        # since a later tier (a live canary) may not measure one at all
        worst = max(
            (float(v.metrics.get("error_rate", 0.0)) for v in vs if v.metrics),
            default=0.0,
        )
        if worst > goal.max_error_rate:
            continue
        if any(v.metrics.get("improvement", 1.0) < 1.0 for v in passed if v.metrics):
            continue
        feasible.append((cand, metrics))
    if not feasible:
        return None

    profile_rank = list((goal.constraints or {}).get("rank") or ["quality", "cost"])
    if goal.profile in {"quality_then_cost", "cost_saver"}:
        # Quality is a feasibility constraint (already enforced by the gate);
        # among feasible candidates the profile minimizes cost.
        profile_rank = ["cost", "quality"]
    lower_better = {"cost", "latency", "p95_ms", "error_rate", "strong_share"}

    def key(item: tuple[Candidate, dict[str, float]]):
        cand, metrics = item
        parts: list = []
        floor = goal.min_quality
        if floor is not None and metrics.get("base_quality", floor) < floor:
            # Recovery: prefer the cheapest candidate that restores the floor,
            # otherwise the one closest to it.
            q = float(metrics.get("quality", 0.0))
            parts += [0, float(metrics.get("cost", 0.0))] if q >= floor else [1, -q]
        for name in profile_rank:
            val = float(metrics.get(name, 0.0))
            parts.append(val if name in lower_better else -val)
        parts.append(cand.config_digest)
        return tuple(parts)

    feasible.sort(key=key)
    return feasible[0][0]

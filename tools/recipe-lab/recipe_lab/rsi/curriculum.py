"""Policy complexity curriculum (stages A–E)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from recipe_lab.rsi.models import Finding

SEVERITY_WEIGHT = {"low": 1.0, "medium": 2.0, "high": 4.0, "critical": 8.0}
ACTIONABILITY = {
    "threshold": 1.0,
    "rule": 1.0,
    "fast": 0.8,
    "modelrefs_ladder": 0.7,
    "session_policy": 0.6,
    "topology": 0.3,
    "none": 0.0,
}


@dataclass
class StageAdvice:
    stage: str
    allowed_proposers: list[str]
    detail: str


def score_finding(finding: Finding) -> float:
    import math

    sev = SEVERITY_WEIGHT.get(finding.severity, 1.0)
    act = ACTIONABILITY.get(finding.recommended_proposer, 0.5)
    if finding.handoff:
        act = 0.0
    return sev * math.log1p(max(finding.support, 0)) * act


def advise_stage(
    findings: Sequence[Finding],
    *,
    topology_enabled: bool,
    has_signal_truth: bool,
) -> StageAdvice:
    classes = {f.class_name for f in findings}
    if any(c.startswith("session.") for c in classes):
        return StageAdvice(
            "E",
            ["session_policy", "fast"],
            "session/tool-loop findings dominate",
        )
    structural = {"decision_mismatch", "E2_policy", "policy_gap"} & classes
    if structural and topology_enabled:
        support = sum(f.support for f in findings if f.class_name in structural)
        if support >= 20:
            return StageAdvice(
                "D",
                [
                    "topology",
                    "evolve",
                    "space_evolve",
                    "space_bo",
                    "bayes_ladder",
                    "threshold_bo",
                    "rule",
                    "fast",
                ],
                "stable structural mismatch; topology unlocked",
            )
    if has_signal_truth and ({"E1_signal", "E2_policy"} & classes):
        return StageAdvice(
            "C",
            [
                "threshold",
                "threshold_bo",
                "space_bo",
                "rule",
                "fast",
                "modelrefs_ladder",
                "bayes_ladder",
                "evolve",
                "space_evolve",
            ],
            "signal/policy findings with truth available",
        )
    if {"overprovisioned", "underpowered", "E3_capability"} & classes:
        return StageAdvice(
            "B",
            [
                "modelrefs_ladder",
                "bayes_ladder",
                "threshold_bo",
                "space_bo",
                "evolve",
                "space_evolve",
                "fast",
            ],
            "cost/capability ladder refinement",
        )
    return StageAdvice(
        "A",
        ["fast", "modelrefs_ladder", "bayes_ladder", "threshold_bo", "space_bo"],
        "flat bootstrap / low evidence",
    )


FINDING_PROPOSER_TABLE = {
    "overprovisioned": "modelrefs_ladder",
    "underpowered": "modelrefs_ladder",
    "E3_capability": "modelrefs_ladder",
    "unwinnable": "none",
    "E1_signal": "threshold",
    "decision_mismatch": "rule",
    "E2_policy": "rule",
    "session.lane_flap": "session_policy",
    "session.tool_loop_interrupted": "session_policy",
    "policy_gap": "topology",
    "promotion.regressed": "none",
}


def recommend_proposer(class_name: str) -> str:
    return FINDING_PROPOSER_TABLE.get(class_name, "fast")

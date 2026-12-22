"""Diagnoser over full-information replay evidence (served-model outcome classes).

Evidence items carry ``served: true`` on the row of the model the active recipe
actually routed that case to, so each served case is classified recipe-lab style:

    overprovisioned  served correct, a cheaper model was also correct
    underpowered     served wrong, some other model was correct
    unwinnable       nobody correct (counted, never an error: unknown != wrong)
    good_fit         served correct and no cheaper model was correct

``decision_mismatch`` fires when different domains show opposite diagnoses under
the same decision, which a flat policy cannot fix.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

from recipe_lab.rsi.curriculum import recommend_proposer
from recipe_lab.rsi.ids import new_id
from recipe_lab.rsi.models import EvidenceBundle, Finding, ResolvedGoal, Version


def _severity(rate: float) -> str:
    return "high" if rate >= 0.30 else "medium" if rate >= 0.10 else "low"


class OutcomeStatsDiagnoser:
    def __init__(
        self,
        *,
        min_cases: int = 30,
        over_rate: float = 0.05,
        under_rate: float = 0.03,
        mismatch_support: int = 20,
    ) -> None:
        self.min_cases, self.over_rate, self.under_rate = (
            min_cases,
            over_rate,
            under_rate,
        )
        self.mismatch_support = mismatch_support

    def classify(self, items: Sequence[Mapping]) -> dict[str, dict[str, list[str]]]:
        """decision -> class -> [domain per case]."""
        by_case: dict[tuple[str, str], list[Mapping]] = defaultdict(list)
        for it in items:
            by_case[
                (str(it.get("decision") or "default"), str(it.get("case_id")))
            ].append(it)
        out: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for (dec, _), rows in by_case.items():
            served = next((r for r in rows if r.get("served")), None)
            if served is None:
                continue
            domain = str(served.get("domain") or "")
            s_cost = float(served.get("cost", 0.0))
            ok = bool(served.get("correct"))
            others = [r for r in rows if r is not served]
            if ok:
                cheaper_ok = any(
                    bool(r.get("correct")) and float(r.get("cost", 0.0)) < s_cost
                    for r in others
                )
                out[dec]["overprovisioned" if cheaper_ok else "good_fit"].append(domain)
            else:
                any_ok = any(bool(r.get("correct")) for r in others)
                out[dec]["underpowered" if any_ok else "unwinnable"].append(domain)
        return out

    def diagnose(
        self, bundle: EvidenceBundle, goal: ResolvedGoal, version: Version
    ) -> list[Finding]:
        findings: list[Finding] = []
        classes = self.classify(bundle.items)
        for dec, cls in classes.items():
            total = sum(len(v) for v in cls.values())
            if total < self.min_cases:
                continue
            for name, thr in (
                ("overprovisioned", self.over_rate),
                ("underpowered", self.under_rate),
            ):
                n = len(cls.get(name, []))
                if n / total >= thr:
                    findings.append(
                        Finding(
                            id=new_id("fnd"),
                            class_name=name,
                            severity=_severity(n / total),
                            scope={"decision": dec},
                            support=n,
                            evidence_refs=[f"evidence:{bundle.window}"],
                            recommended_proposer=recommend_proposer(name),
                            metric_delta={"rate": n / total},
                        )
                    )
            findings.extend(self._mismatch(dec, cls, bundle.window))
        findings.sort(key=lambda f: -f.support)
        return findings

    def _mismatch(self, dec, cls, window) -> list[Finding]:
        per_dom: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for name, doms in cls.items():
            for d in doms:
                per_dom[d][name] += 1
        over_doms, under_doms = [], []
        for d, c in per_dom.items():
            tot = sum(c.values())
            if tot < 15:
                continue
            if c.get("overprovisioned", 0) / tot >= 0.25:
                over_doms.append((d, tot))
            if c.get("underpowered", 0) / tot >= 0.10:
                under_doms.append((d, tot))
        if over_doms and under_doms:
            support = sum(t for _, t in over_doms + under_doms)
            if support >= self.mismatch_support:
                return [
                    Finding(
                        id=new_id("fnd"),
                        class_name="decision_mismatch",
                        severity="high",
                        scope={
                            "decision": dec,
                            "over": [d for d, _ in over_doms],
                            "under": [d for d, _ in under_doms],
                        },
                        support=support,
                        evidence_refs=[f"evidence:{window}"],
                        recommended_proposer=recommend_proposer("decision_mismatch"),
                    )
                ]
        return []

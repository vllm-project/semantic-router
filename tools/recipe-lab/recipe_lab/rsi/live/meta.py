"""Meta step of the live loop: tune the improver's policy on its own history.

One trial runs the d3 proposer with a candidate policy on the current replay
and scores the best document it finds on the dev fold. Nothing is deployed: a
policy only changes how the next real round searches. Adoption needs a paired
confidence interval above zero, and is written to the ledger.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from recipe_lab.rsi.d3 import CountingBackend, D3ItemProposer
from recipe_lab.rsi.evolve.objective import make_objective, summarize
from recipe_lab.rsi.meta import ImproverPolicy, MetaTuner
from recipe_lab.rsi.resolve import resolve_goal


def meta_tune(
    orch: Any, workdir: Path, *, seeds: int = 4, proposals: int = 4, round_id: int = 0
) -> dict[str, Any]:
    from recipe_lab.rsi.configspace import default_space

    tel = orch.telemetry
    base_prop = tel.get("proposer") or orch.registry.get("stage_bo")
    if base_prop is None:
        return {"status": "no_proposer"}
    backend = getattr(tel["backend"], "_b", tel["backend"])
    active = orch.versions.get_active()
    inv = orch.inventory.snapshot(orch.intent)
    goal = resolve_goal(orch.intent, inv)
    findings = orch.diagnoser.diagnose(
        orch.evidence.query("latest", goal), goal, active
    )
    if not findings:
        return {"status": "no_findings"}
    ref = summarize(backend.run(active.document, "dev"))
    objective = make_objective(goal, ref)
    floor = objective(ref)
    space = getattr(base_prop, "space", None) or default_space()
    budget = getattr(base_prop, "budget", None) or getattr(
        base_prop, "max_evaluations", 24
    )

    def trial(policy: ImproverPolicy, seed: int) -> float:
        prop = D3ItemProposer(
            CountingBackend(backend),
            space,
            base_prop.evidence,
            base_prop.client,
            domain_labels=base_prop.domain_labels,
            budget=budget,
            refine=True,
            policy=policy,
            rng=random.Random(seed),
        )
        best = floor
        for c in prop.propose(findings, active, goal, inv, orch.intent):
            best = max(best, objective(summarize(backend.run(c.document, "dev"))))
        return best

    current = ImproverPolicy.load(workdir / "improver_policy.json")
    res = MetaTuner(
        trial, seeds=seeds, proposals=proposals, rng=random.Random(round_id)
    ).tune(current, round_id=round_id)
    out = {
        "status": "adopted" if res.adopted else "kept",
        "tried": res.tried,
        "policy": res.policy.to_dict(),
    }
    orch.ledger.append("policy.meta", {**out, "log": res.log})
    if res.adopted:
        res.policy.save(workdir / "improver_policy.json")
        base_prop.apply_policy(res.policy)
    return out

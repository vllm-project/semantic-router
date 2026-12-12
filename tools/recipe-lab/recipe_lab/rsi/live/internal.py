"""Closed loop for RSI's own compute through the local router.

Every generative call RSI makes (agent drafts, judges, probes) goes to
``vllm-sr/rsi-internal``. Admission and known-answer probes write result
signals against those replay ids. The actuator's render path reads the same
signals through ``rank_internal``, so the next write of the config puts the
cheapest model that has proven itself first. Agent plugins stay optional in
the sense that admission can reject them, but the loop keeps trying to fill
the configured slots each round.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from recipe_lab.rsi.extend import PluginWriter
from recipe_lab.rsi.feedback import FeedbackIntake, RouterLLM
from recipe_lab.rsi.models import VerdictResult

# Cheap known-answer probes: enough to label whatever the router picked.
_PROBES = [
    ("What is 2+2? Reply with only the number.", re.compile(r"\b4\b")),
    ("Spell the word cat backwards. Reply with only that word.", re.compile(r"\btac\b", re.I)),
    ("Is 9 a prime number? Reply yes or no.", re.compile(r"\bno\b", re.I)),
]


def _passed(verdicts: list[Any]) -> bool:
    if not verdicts:
        return False
    if any(v.result == VerdictResult.FAIL for v in verdicts):
        return False
    return any(v.result == VerdictResult.PASS for v in verdicts)


class InternalLoop:
    """Own the router-backed LLM, fill agent slots, probe, refresh preference order."""

    def __init__(
        self,
        orch: Any,
        settings: Any,
        store: Any,
        *,
        bench: Callable[[str, bool], Any],
        llm: RouterLLM | None = None,
        intake: FeedbackIntake | None = None,
    ) -> None:
        self.orch, self.settings, self.store, self.bench = orch, settings, store, bench
        path = settings.outcomes_path
        self.intake = intake if intake is not None else (FeedbackIntake(path) if path else None)
        self.llm = llm or RouterLLM(settings.router_url)
        self.probe_i = 0
        self.log: list[dict[str, Any]] = []

    # -------------------------------------------------------------- agents
    def fill_agents(self) -> dict[str, Any]:
        want = int(self.settings.agent_plugins or 0)
        if want <= 0 or self.orch.versions.get_active() is None:
            return {"wrote": False, "reason": "disabled"}
        have = [n for n, _ in self.store.active() if n.startswith("agent_")]
        if len(have) >= want:
            return {"wrote": False, "reason": "full", "active": len(have)}
        writer = PluginWriter(self.llm, lambda src: self.bench(src, True), intake=self.intake)
        brief = (
            "Write a proposer for an LLM router. Goal: cut cost while keeping answer quality; "
            "the document lists decisions with modelRefs and algorithm thresholds. Prefer small, "
            "local changes that the admission benchmark can measure."
        )
        src, hist = writer.write(brief)
        out: dict[str, Any] = {"wrote": bool(src), "history": hist, "selected_model": self.llm.last_model}
        if src:
            name = f"agent_{len(have)}"
            self.store.save(name, src, self.bench(src, True).to_dict())
            from recipe_lab.rsi.extend import PluginProposer

            prop = PluginProposer(name, src, self.orch.telemetry["backend"], require_isolation=True)
            self.orch.registry.update({name: prop})
            if name not in self.orch.intent.long_loop.proposers:
                self.orch.intent.long_loop.proposers.append(name)
            out["name"] = name
        self.log.append({"kind": "agent", **out})
        return out

    # --------------------------------------------------------------- probes
    def probe(self) -> dict[str, Any] | None:
        """One known-answer call through the alias; label the served model."""
        q, pat = _PROBES[self.probe_i % len(_PROBES)]
        self.probe_i += 1
        try:
            text = self.llm.chat([{"role": "user", "content": q}], max_tokens=16)
        except Exception as e:  # noqa: BLE001 - a probe must never break the round
            return {"ok": False, "error": f"{type(e).__name__}: {e}"[:160]}
        rid, model = self.llm.last_replay_id, self.llm.last_model
        ok = bool(pat.search(text or ""))
        if self.intake and rid and model:
            self.intake.submit(rid, model, "good_fit" if ok else "underpowered", source="internal_probe")
        out = {"ok": True, "correct": ok, "model": model, "replay_id": rid}
        self.log.append({"kind": "probe", **out})
        return out

    # -------------------------------------------------------------- refresh
    def refresh_order(self) -> dict[str, Any] | None:
        """Rewrite the active config so ``rank_internal`` can reorder rsi-internal."""
        if not self.settings.internal_llm:
            return None
        active = self.orch.versions.get_active()
        if active is None:
            return None
        try:
            self.orch.actuator.apply(active.document, mode="full")
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"{type(e).__name__}: {e}"[:160]}
        return {"ok": True}

    # ---------------------------------------------------------------- hook
    def track_plugins(self, candidates: Any, verdicts: Any) -> None:
        by: dict[str, list[Any]] = {}
        for v in verdicts:
            by.setdefault(v.candidate_id, []).append(v)
        count: dict[str, list[int]] = {}
        active = {n for n, _ in self.store.active()}
        for c in candidates:
            if c.proposer not in active:
                continue
            row = count.setdefault(c.proposer, [0, 0])
            row[0] += 1
            row[1] += int(_passed(by.get(c.id, [])))
        for name, (proposed, passed) in count.items():
            self.store.record(name, proposed, passed)

    def __call__(self, candidates: Any = None, verdicts: Any = None, picked: Any = None) -> None:
        self.track_plugins(candidates or [], verdicts or [])
        self.fill_agents()
        self.probe()
        self.refresh_order()

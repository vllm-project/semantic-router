"""Host side of a plugin: build the request, sandbox the call, vet the output."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from typing import Any

from recipe_lab.rsi.evolve.candidates import build_candidate
from recipe_lab.rsi.evolve.objective import make_objective, summarize
from recipe_lab.rsi.extend.sandbox import SandboxError, run_plugin
from recipe_lab.rsi.validate import real_schema_errors

MAX_DOC_BYTES = 400_000


def vet(docs: Sequence[Any], base: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
    """Keep only well-formed documents of the same shape as the incumbent."""
    import json

    out: list[tuple[dict[str, Any], str]] = []
    for item in docs:
        if not isinstance(item, dict) or not isinstance(item.get("document"), dict):
            continue
        doc = item["document"]
        if (
            len(json.dumps(doc)) > MAX_DOC_BYTES
            or not isinstance(doc.get("recipes"), list)
            or not doc["recipes"]
        ):
            continue
        if real_schema_errors(doc):
            continue
        out.append((doc, str(item.get("summary", ""))[:200]))
    return out


class PluginProposer:
    ungated = True  # decides from evidence, not from the hand-written stage curriculum

    def __init__(
        self,
        name: str,
        source: str,
        backend: Any,
        *,
        top_k: int = 2,
        timeout: float = 20.0,
        wrapper: Sequence[str] | None = None,
        require_isolation: bool = False,
        stats: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        on_call: Callable[[str, int, str | None], None] | None = None,
    ) -> None:
        self.name, self.source, self.backend = name, source, backend
        self.top_k, self.timeout, self.wrapper = top_k, timeout, wrapper
        self.require_isolation = require_isolation
        self.stats, self.on_call = stats, on_call

    def suggest(self, document: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
        request = {
            "document": copy.deepcopy(document),
            "stats": self.stats(document) if self.stats else {},
            "max_candidates": self.top_k * 2,
        }
        try:
            raw = run_plugin(
                self.source,
                request,
                timeout=self.timeout,
                wrapper=self.wrapper,
                require_isolation=self.require_isolation,
            )
        except SandboxError as e:
            if self.on_call:
                self.on_call(self.name, 0, str(e))
            return []
        return vet(raw[: self.top_k * 4], document)

    def propose(self, findings, version, goal, inventory, intent):
        docs = self.suggest(version.document)
        if self.on_call:
            self.on_call(self.name, len(docs), None)
        if not docs:
            return []
        ref = summarize(self.backend.run(version.document, "calib"))
        objective = make_objective(goal, ref)
        base = objective(ref)
        scored = sorted(
            (
                (objective(summarize(self.backend.run(d, "calib"))), d, s)
                for d, s in docs
            ),
            key=lambda t: t[0],
            reverse=True,
        )
        out = []
        for y, d, s in scored[: self.top_k]:
            if y <= base + 1e-9:
                continue
            c = build_candidate(
                self.name,
                version,
                d,
                f"plugin {self.name}: {s} (calib {base:+.4f} -> {y:+.4f})",
                findings,
            )
            if c:
                out.append(c)
        return out

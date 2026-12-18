"""The pruner as a proposer: it suggests the smaller document, the gate decides."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from recipe_lab.rsi.evolve.candidates import build_candidate
from recipe_lab.rsi.prune.components import Component, Protection
from recipe_lab.rsi.prune.engine import PruneConfig, Pruner


def default_protection(
    domains: Sequence[str] = (), names: Sequence[str] = ()
) -> Protection:
    """Never remove the learner's own instruments or what the operator named.

    The domain probes (one decision per domain, there so replay records the
    domain) and the replay plugin are how RSI sees; removing them would blind it.
    """
    prot = Protection(names=set(names))
    probe = {str(d) for d in domains}
    prot.predicates.append(lambda c: c.kind == "decision" and c.key in probe)
    prot.predicates.append(
        lambda c: c.kind == "signal" and c.key.split("|", 1)[-1] in probe
    )
    prot.predicates.append(
        lambda c: c.kind == "plugin" and c.key.endswith("|router_replay")
    )
    return prot


class PrunerProposer:
    name = "prune"
    ungated = True

    def __init__(
        self,
        backend: Any,
        *,
        cfg: PruneConfig | None = None,
        protected: Callable[[Component], bool] | None = None,
        usage: Callable[[Component], tuple[int, int]] | None = None,
        every: int = 1,
    ) -> None:
        self.backend, self.cfg, self.protected, self.usage = (
            backend,
            cfg,
            protected,
            usage,
        )
        self.every, self._calls = max(1, every), 0
        self.last = None

    def propose(self, findings, version, goal, inventory, intent):
        self._calls += 1
        if (self._calls - 1) % self.every:
            return []
        try:
            res = Pruner(
                self.backend, goal, self.cfg, protected=self.protected, usage=self.usage
            ).run(version.document)
        except Exception:  # not enough replay yet, etc.: nothing to propose
            return []
        self.last = res
        if not res.n_removed:
            return []
        gone = [str(c) for c in res.removed + res.free]
        cand = build_candidate(
            self.name,
            version,
            res.document,
            f"prune {len(gone)} components: "
            + ", ".join(gone[:8])
            + (" ..." if len(gone) > 8 else ""),
            findings,
        )
        return [cand] if cand else []

"""A minimal agent that writes a plugin, reads its admission report, and revises.

The model is whatever the router serves under the internal alias, so there is no
extra thing for the operator to configure. Nothing it writes is trusted: each
draft goes through the same sandbox and admission benchmark as a hand-written
plugin, and the report (or the crash) is fed back as the next prompt.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from recipe_lab.rsi.extend.admission import AdmissionReport

CONTRACT = """You write a Python module with one function:

def propose(request: dict) -> list[dict]:
    # request["document"]: the current router recipe document (JSON-like dict)
    # request["stats"]: summary of evidence (may be empty)
    # request["max_candidates"]: how many suggestions are useful
    # return [{"document": <modified copy of request["document"]>, "summary": "why"}, ...]

Rules: standard library only; no network, files or subprocesses; finish in a few
seconds; never modify request in place (use copy.deepcopy). Suggest changes that
make routing cheaper at equal quality, or more accurate. The host scores every
suggestion on held-out replay data and keeps your module only if it helps.
Reply with the module in a single ```python block."""

_CODE = re.compile(r"```(?:python)?\n(.*?)```", re.S)


def _extract(text: str) -> str:
    m = _CODE.search(text)
    return (m.group(1) if m else text).strip() + "\n"


class PluginWriter:
    def __init__(
        self,
        llm: Any,
        benchmark: Callable[[str], AdmissionReport],
        *,
        rounds: int = 3,
        intake: Any = None,
    ) -> None:
        self.llm, self.benchmark, self.rounds, self.intake = (
            llm,
            benchmark,
            rounds,
            intake,
        )

    def _label(self, admitted: bool) -> None:
        """The draft's admission result is the result signal of the call that wrote it."""
        rid, model = getattr(self.llm, "last_replay_id", None), getattr(
            self.llm, "last_model", None
        )
        if self.intake and rid and model:
            self.intake.submit(
                rid,
                model,
                "good_fit" if admitted else "underpowered",
                source="plugin_admission",
            )

    def write(
        self, brief: str, seed_example: str | None = None
    ) -> tuple[str | None, list[dict[str, Any]]]:
        history: list[dict[str, Any]] = []
        messages = [
            {"role": "system", "content": CONTRACT},
            {
                "role": "user",
                "content": brief
                + (
                    f"\n\nA working example:\n```python\n{seed_example}```"
                    if seed_example
                    else ""
                ),
            },
        ]
        for i in range(self.rounds):
            source = _extract(
                self.llm.chat(
                    messages, max_tokens=1500, temperature=0.2 if i == 0 else 0.5
                )
            )
            rep = self.benchmark(source)
            self._label(rep.admitted)
            history.append(
                {"round": i, "admitted": rep.admitted, "report": rep.to_dict()}
            )
            if rep.admitted:
                return source, history
            messages += [
                {"role": "assistant", "content": f"```python\n{source}```"},
                {
                    "role": "user",
                    "content": "Not admitted. Report: "
                    + json.dumps(
                        {
                            k: v
                            for k, v in rep.to_dict().items()
                            if k
                            in ("reason", "crashes", "mean_dev_gain", "invalid_docs")
                        }
                    )
                    + "\nRevise the module.",
                },
            ]
        return None, history

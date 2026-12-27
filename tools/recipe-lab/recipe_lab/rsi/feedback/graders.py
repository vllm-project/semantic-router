"""Graders turn raw material (an answer key, two answers) into verdicts."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

from recipe_lab.rsi.feedback.intake import FeedbackIntake


class AnswerKeyGrader:
    """Exact-answer tasks: ``key(replay_record) -> expected`` and ``extract(text)``."""

    def __init__(
        self,
        key: Callable[[dict[str, Any]], str | None],
        extract: Callable[[str], str | None],
    ) -> None:
        self.key, self.extract = key, extract

    def grade(self, record: dict[str, Any], answer: str) -> str | None:
        want = self.key(record)
        got = self.extract(answer)
        if want is None or got is None:
            return None
        return "good_fit" if got == want else "underpowered"


def _opaque(key: str, *parts: str) -> str:
    return hashlib.sha256((key + "\x00" + "\x00".join(parts)).encode()).hexdigest()[:16]


_PICK = re.compile(r"\b(FIRST|SECOND|TIE)\b", re.I)


class PairwiseJudgeGrader:
    """Blinded pairwise judging with the router's own dataset and judge-task API.

    The router builds a manifest (which model gave which answer, by digest) and
    blinded tasks (two answers per pair, each pair in both orders). A judge model
    picks a side per task; a pair counts only when both orders agree. The winner
    is ``good_fit``, the loser ``underpowered``, a tie makes both ``good_fit``.
    """

    def __init__(
        self,
        mgmt_url: str,
        llm: Any,
        intake: FeedbackIntake,
        *,
        blinding_key: str,
        fetch: Callable[[str], dict[str, Any]] | None = None,
        source: str = "pairwise_judge",
    ) -> None:
        self.base = mgmt_url.rstrip("/") + "/api/v1/observability/replays/dataset"
        self.llm, self.intake, self.key, self.source = llm, intake, blinding_key, source
        self._fetch = fetch or self._http

    @staticmethod
    def _http(url: str) -> dict[str, Any]:
        with urllib.request.urlopen(url, timeout=60) as r:
            return json.loads(r.read().decode())

    def _ask(self, task: dict[str, Any]) -> str:
        self._calls = getattr(self, "_calls", {})
        text = self.llm.chat(
            [
                {
                    "role": "system",
                    "content": "You compare two answers to the same request. Reply with exactly one word: FIRST, SECOND or TIE.",
                },
                {
                    "role": "user",
                    "content": f"Request:\n{task['input']}\n\nFIRST answer:\n{task['first']['text']}\n\nSECOND answer:\n{task['second']['text']}\n\nWhich answer is more correct and helpful?",
                },
            ],
            max_tokens=8,
        )
        self._calls[task["id"]] = (
            getattr(self.llm, "last_replay_id", None),
            getattr(self.llm, "last_model", None),
        )
        m = _PICK.search(text or "")
        return m.group(1).upper() if m else "TIE"

    def run(
        self, *, seed: str = "rsi", split: str = "all:1", limit: int | None = None
    ) -> dict[str, int]:
        q = urllib.parse.urlencode({"seed": seed, "split": split})
        manifest = self._fetch(f"{self.base}?{q}")
        tasks = self._fetch(
            f"{self.base}/judge-tasks?{q}&{urllib.parse.urlencode({'blinding_key': self.key})}"
        )["tasks"]
        arms: dict[str, tuple[str, str]] = {}  # arm -> (replay id, model)
        for ex in manifest.get("examples", []):
            for i, sh in enumerate(ex.get("shadows") or []):
                arms[_opaque(self.key, "arm", ex["id"], str(i), "true")] = (
                    ex["lineage"]["replay_id"],
                    ex["primary"]["model"],
                )
                arms[_opaque(self.key, "arm", ex["id"], str(i), "false")] = (
                    ex["lineage"]["replay_id"],
                    sh["model"],
                )
        pairs: dict[str, list[str]] = {}
        if limit:
            keep = list(dict.fromkeys(t["pair"] for t in tasks))[:limit]
            tasks = [t for t in tasks if t["pair"] in set(keep)]
        for t in tasks:
            pick = self._ask(t)
            arm = {"FIRST": t["first"]["arm"], "SECOND": t["second"]["arm"]}.get(
                pick, "TIE"
            )
            pairs.setdefault(t["pair"], []).append((t, arm))  # type: ignore[arg-type]
        done = {"pairs": 0, "recorded": 0, "ties": 0, "disagree": 0}
        for _pair, votes in pairs.items():
            if len(votes) != 2:
                continue
            (t0, a0), (_, a1) = votes  # type: ignore[misc]
            done["pairs"] += 1
            arm_a, arm_b = t0["first"]["arm"], t0["second"]["arm"]
            if a0 == a1 and a0 != "TIE":
                win, lose = (arm_a, arm_b) if a0 == arm_a else (arm_b, arm_a)
                outcome = [(win, "good_fit"), (lose, "underpowered")]
            elif a0 == a1:
                outcome = [(arm_a, "good_fit"), (arm_b, "good_fit")]
                done["ties"] += 1
            else:  # the verdict follows the slot, not the answer: no information
                done["disagree"] += 1
                self._label_judge_calls((t0, a0), votes[1], "underpowered")
                continue
            self._label_judge_calls((t0, a0), votes[1], "good_fit")
            for arm, verdict in outcome:
                if arm in arms:
                    rid, model = arms[arm]
                    done["recorded"] += int(
                        self.intake.submit(rid, model, verdict, source=self.source)
                    )
        return done

    def _label_judge_calls(self, v0: Any, v1: Any, verdict: str) -> None:
        """A judge call is good when its pair was judged consistently across both orders."""
        for t, _ in (v0, v1):
            rid, model = self._calls.get(t["id"], (None, None))
            if rid and model:
                self.intake.submit(rid, model, verdict, source="judge_consistency")

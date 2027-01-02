"""A bounded, process-local view of Hermes delegations."""

import json
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from threading import Lock

_MAX_PARENTS = 32
_MAX_TURNS = 2  # The original turn and one Hermes schema retry.
_UNKNOWN = "completion unknown"
_UNFINISHED = ("failed", "interrupted", "blocked", "stalled", "timeout", "error")


def _receipt_outcome(entry):
    # A budget-exhausted child with a nonempty summary also has status=completed.
    # Translate only known values. The error and summary can contain private text.
    status, reason = entry.get("status"), entry.get("exit_reason")
    if reason == "max_iterations":
        return "incomplete", "iteration limit reached"
    for value in (reason, status):
        if value in _UNFINISHED:
            return "incomplete", "timed out" if value == "timeout" else value
    if entry.get("truncated") is True:
        return "incomplete", "truncated"
    if status == reason == "completed":
        return "completed", ""
    return _UNKNOWN, ""


@dataclass
class _Completion:
    """One child activation. A continuation reuses the session and task IDs."""

    previous_turns: frozenset[str] | None = None
    model_turn: str | None = None
    timed_turns: set[str] = field(default_factory=set)
    ambiguous: bool = False
    endings: dict[str, str] = field(default_factory=dict)
    failed: bool = False

    def restart(self):
        # The previous turn end can be observed even if its response was
        # delayed. Do not let either event count again after a continuation.
        known = self.timed_turns.union(self.endings)
        if self.model_turn:
            known.add(self.model_turn)
        # A continuation may stop without producing any fresh evidence.
        return _Completion(previous_turns=frozenset(known or self.previous_turns or ()))

    def end(self, turn, completed, failed, interrupted):
        if not isinstance(turn, str) or not turn:
            return
        if self.previous_turns and turn in self.previous_turns:
            return
        result = _UNKNOWN
        if failed is True or interrupted is True or completed is False:
            result = "incomplete"
        elif completed is True:
            result = "completed"
        # Hermes can run one schema retry. Keep the turns separate even if
        # their callbacks overlap, without retaining an unbounded history.
        if turn not in self.endings and len(self.endings) >= _MAX_TURNS:
            return
        if self.endings.setdefault(turn, result) != result:
            self.endings[turn] = _UNKNOWN

    def describe(self):
        if self.failed:
            return "incomplete"
        if self.ambiguous:
            return _UNKNOWN
        # An unobserved retry could be newer than the last seen response.
        if len(self.endings) > 1 and not self.endings.keys() <= self.timed_turns:
            return _UNKNOWN
        if self.model_turn:
            return self.endings.get(self.model_turn, _UNKNOWN)
        # A late end from before a continuation cannot finish the new run.
        if self.previous_turns is not None or len(self.endings) != 1:
            return _UNKNOWN
        return next(iter(self.endings.values()))


@dataclass(frozen=True)
class _Row:
    brief: str
    details: str
    outcome: str


@dataclass(frozen=True)
class _Dispatch:
    handles: tuple[str, ...]
    refusals: tuple[str, ...]


@dataclass
class _Child:
    parent: str
    session: str
    task: str
    active: bool = True
    observed: str = "unknown"
    last_request: float | None = None
    loads: int = 0
    reused: int = 0
    after_edit: int = 0
    missing_skill_flags: bool = False
    completion: _Completion = field(default_factory=_Completion)

    def observe(self, name, turn_id, started_at):
        # A retry or continuation can reuse both child IDs. Order requests
        # within that child by the Hermes timestamp, never by callback order.
        if self.completion.previous_turns and turn_id in self.completion.previous_turns:
            return
        if (
            started_at is not None
            and turn_id
            and len(self.completion.timed_turns) < _MAX_TURNS
        ):
            self.completion.timed_turns.add(turn_id)
        if started_at is not None and self.last_request is not None:
            if started_at < self.last_request:
                return
            if started_at == self.last_request:
                if self.completion.model_turn != turn_id or self.observed != name:
                    self.observed = "unknown"
                    self.completion.ambiguous = True
                return
        self.last_request = started_at
        self.observed = name or "unknown"
        self.completion.model_turn = turn_id
        self.completion.ambiguous = not turn_id

    def summary(self):
        if not self.loads or self.missing_skill_flags:
            return "skills unknown"
        return f"skills loads={self.loads} reused={self.reused} after_edit={self.after_edit}"


def read_receipt(raw):
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, RecursionError):
            return {}
    return raw if isinstance(raw, dict) else {}


def _vsr_entries(entries):
    if isinstance(entries, list):
        for entry in entries:
            route = entry.get("route") if isinstance(entry, dict) else None
            if isinstance(route, dict) and route.get("backend") == "vsr":
                yield entry, route


class Activity:
    """Join by Hermes IDs only. Never retain prompts, skills, tool results or summaries."""

    def __init__(self):
        self._lock = Lock()
        self._children = deque(maxlen=128)
        self._last = OrderedDict()
        self._attempts = OrderedDict()

    def attempt(self, session, started_at, outcome):
        """Keep only the latest observed request status per session, never its body."""
        if not session:
            return
        with self._lock:
            if previous := self._attempts.get(session):
                when, last = previous
                if started_at < when:
                    return
                if started_at == when and last != outcome:
                    outcome = None
            self._attempts[session] = (started_at, outcome)
            self._attempts.move_to_end(session)
            if len(self._attempts) > _MAX_PARENTS:
                self._attempts.popitem(last=False)

    def generation(self, session):
        with self._lock:
            return self._attempts.get(session, (None, None))[1]

    def start(self, parent, session, task):
        if parent and session and task:
            with self._lock:
                # A continued child can restart with the same three IDs.
                child = self._child(parent, task)
                if child and not child.active and child.session == session:
                    self._children.remove(child)
                    child.active = True
                    child.observed = "unknown"
                    child.completion = child.completion.restart()
                else:
                    child = _Child(parent, session, task)
                self._children.append(child)

    def _by_ids(self, session, task):
        # Turn, model and skill events have no parent ID. Require both child IDs.
        matches = [c for c in self._children if c.session == session and c.task == task]
        return matches[0] if len(matches) == 1 else None

    def model(self, session, task, name, turn_id=None, *, started_at=None):
        with self._lock:
            child = self._by_ids(session, task)
            # A late response needs both an identity and a position in time.
            if child and (child.active or (turn_id and started_at is not None)):
                child.observe(name, turn_id, started_at)

    def turn_ended(
        self, session, task, turn_id, *, completed, failed=None, interrupted=None
    ):
        # The stop hook can arrive before the turn observer.
        with self._lock:
            if child := self._by_ids(session, task):
                child.completion.end(turn_id, completed, failed, interrupted)

    def load(self, session, task, reused, after_edit):
        with self._lock:
            child = self._by_ids(session, task)
            if child and child.active:
                if type(reused) is not bool or type(after_edit) is not bool:
                    child.missing_skill_flags = True
                    return
                child.loads += 1
                child.reused += reused
                child.after_edit += after_edit

    def stop(self, parent, session, status=None):
        with self._lock:
            matches = [
                c for c in self._children if c.parent == parent and c.session == session
            ]
            if len(matches) == 1:
                child = matches[0]
                child.active = False
                if status in _UNFINISHED:
                    child.completion.failed = True

    def _child(self, parent, task):
        # The result carries subagent_id, not child_session_id. An ambiguous
        # result must not inherit a sibling's observations.
        matches = [c for c in self._children if c.parent == parent and c.task == task]
        return matches[0] if len(matches) == 1 else None

    def _row(self, parent, entry, route):
        index = entry.get("task_index")
        if type(index) is not int or index < 0:
            index = "?"
        if route.get("refused") is True:
            return _Row(f"#{index} refused", f"#{index} refused", "refused")
        child = self._child(parent, entry.get("subagent_id"))
        skills = child.summary() if child else "skills unknown"
        label = route.get("label") or "unknown"
        model = route.get("model")
        effort = route.get("reasoning_effort")
        suffix = f" ({effort})" if effort else ""
        actual = (model or "unknown") + suffix
        fallback = route.get("fallback_activated") is True
        if fallback:
            actual += " [Hermes fallback]"
        outcome, reason = _receipt_outcome(entry)
        note = f" | {reason}" if reason else ""
        # Only collapse an exact match. A fallback can even use the same model ID.
        brief = f"{label} | Hermes {actual}"
        if (
            model
            and not fallback
            and label in (f"light -> {model}", f"strong -> {model}")
        ):
            brief = label + suffix
        return _Row(
            f"#{index} {outcome} | {brief}{note}",
            f"#{index} {label} | Hermes {actual} | {skills}{note} | {outcome}",
            outcome,
        )

    def finish(self, parent, data):
        if not parent:
            return
        entries = data.get("results")
        ids = data.get("subagent_ids")
        with self._lock:
            self._last.pop(parent, None)
            rows = tuple(self._row(parent, e, r) for e, r in _vsr_entries(entries))
            if rows:
                self._last[parent] = rows
            elif data.get("status") == "dispatched" and isinstance(ids, list):
                # Refused tasks have indices but no handles. The order of the
                # surviving handles cannot establish their original indices.
                handles = tuple(i for i in ids if isinstance(i, str) and i)
                refusals = tuple(
                    self._row(parent, entry, route).brief
                    for entry, route in _vsr_entries(data.get("refused"))
                    if route.get("refused") is True
                )
                if handles or refusals:
                    self._last[parent] = _Dispatch(handles, refusals)
            if len(self._last) > _MAX_PARENTS:
                self._last.popitem(last=False)

    def report(self, parent, *, details=True):
        with self._lock:
            last = self._last.get(parent)
            if not last:
                return ""
            if isinstance(last, tuple):
                if details:
                    return "\n".join(row.details for row in last)
                completed = sum(row.outcome == "completed" for row in last)
                lines = [
                    f"Latest delegation | {completed}/{len(last)} completed | /vsr details"
                ]
                lines.extend(row.brief for row in last)
                if any(row.outcome == "incomplete" for row in last):
                    lines.append("Check partial results before relying on the summary.")
                return "\n".join(lines)
            lines = ["Background delegation | intent and fallback unknown"]
            if not details:
                lines[0] += " | /vsr details"
            lines.extend(last.refusals)
            for task in last.handles:
                child = self._child(parent, task)
                if child:
                    state = "active" if child.active else "stopped"
                    outcome = _UNKNOWN if child.active else child.completion.describe()
                    if details:
                        lines.append(
                            f"{task} [{state}] observed {child.observed} | {child.summary()} | {outcome}"
                        )
                    else:
                        lines.append(
                            f"{task} [{state}] {outcome} | observed {child.observed}"
                        )
                else:
                    skills = " | skills unknown" if details else ""
                    lines.append(f"Child unknown{skills} | {_UNKNOWN}")
            return "\n".join(lines)

"""A bounded, process-local view of Hermes delegations."""

import json
from collections import OrderedDict, deque
from dataclasses import dataclass
from threading import Lock

_MAX_PARENTS = 32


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
    loads: int = 0
    reused: int = 0
    after_edit: int = 0
    incomplete: bool = False

    def summary(self):
        if not self.loads or self.incomplete:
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

    def start(self, parent, session, task):
        if parent and session and task:
            with self._lock:
                # A continued child can restart with the same three IDs.
                child = self._child(parent, task)
                if child and not child.active and child.session == session:
                    self._children.remove(child)
                    child.active = True
                else:
                    child = _Child(parent, session, task)
                self._children.append(child)

    def _active(self, session, task):
        # Model and skill events have no parent ID. Require both child IDs.
        matches = [c for c in self._children if c.session == session and c.task == task]
        return matches[0] if len(matches) == 1 and matches[0].active else None

    def model(self, session, task, name):
        if name:
            with self._lock:
                if child := self._active(session, task):
                    child.observed = name

    def load(self, session, task, reused, after_edit):
        with self._lock:
            if child := self._active(session, task):
                if type(reused) is not bool or type(after_edit) is not bool:
                    child.incomplete = True
                    return
                child.loads += 1
                child.reused += reused
                child.after_edit += after_edit

    def stop(self, parent, session):
        with self._lock:
            for child in self._children:
                if child.parent == parent and child.session == session:
                    child.active = False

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
            return f"#{index} refused"
        child = self._child(parent, entry.get("subagent_id"))
        skills = child.summary() if child else "skills unknown"
        actual = route.get("model") or "unknown"
        if effort := route.get("reasoning_effort"):
            actual += f" ({effort})"
        if route.get("fallback_activated") is True:
            actual += " [Hermes fallback]"
        return f"#{index} {route.get('label', 'unknown')} | Hermes {actual} | {skills}"

    def finish(self, parent, data):
        if not parent:
            return
        entries = data.get("results")
        ids = data.get("subagent_ids")
        with self._lock:
            self._last.pop(parent, None)
            rows = [self._row(parent, e, r) for e, r in _vsr_entries(entries)]
            if rows:
                self._last[parent] = "\n".join(rows)
            elif data.get("status") == "dispatched" and isinstance(ids, list):
                # Refused tasks have indices but no handles. The order of the
                # surviving handles cannot establish their original indices.
                handles = tuple(i for i in ids if isinstance(i, str) and i)
                refusals = tuple(
                    self._row(parent, entry, route)
                    for entry, route in _vsr_entries(data.get("refused"))
                    if route.get("refused") is True
                )
                if handles or refusals:
                    self._last[parent] = _Dispatch(handles, refusals)
            if len(self._last) > _MAX_PARENTS:
                self._last.popitem(last=False)

    def report(self, parent):
        with self._lock:
            last = self._last.get(parent)
            if not last:
                return "No vSR delegation to show for this session."
            if isinstance(last, str):
                return last
            lines = ["Background delegation | intent and fallback unknown"]
            lines.extend(last.refusals)
            for task in last.handles:
                child = self._child(parent, task)
                if child:
                    state = "active" if child.active else "stopped"
                    lines.append(
                        f"{task} [{state}] observed {child.observed} | {child.summary()}"
                    )
                else:
                    lines.append("Child unknown | skills unknown")
            return "\n".join(lines)

"""Observe the first changed delivery on each fixed development stream."""

import json
from collections import defaultdict

from recipe_lab.core.loop_evidence import digest
from recipe_lab.evidence.signal_evidence import request_key, tool_window
from recipe_lab.search import rule_replay


def _hash(value):
    return digest(json.dumps(value, sort_keys=True).encode())


def _streams(cases, scope, rows):
    """Use committed sequence numbers or the ordered calls of a measured case."""
    lookup = {request_key(row): row for row in rows}
    if (
        len(lookup) != len(rows)
        or lookup.keys() != scope.keys()
        or set(scope.values()) != cases.keys()
    ):
        return None
    streams = defaultdict(dict)
    by_task = defaultdict(set)
    for key, task in scope.items():
        by_task[task].add(key)
    for task, keys in by_task.items():
        calls = (cases[task].get("usage") or {}).get("calls") or []
        ordered = [call.get("replay_id") for call in calls]
        if any("tool_window" in lookup[key] for key in keys):
            for key in keys:
                trace = tool_window(lookup[key].get("tool_window"))
                if not trace or not trace["committed"]:
                    return None
                stream = streams[task, trace["session"]]
                if trace["sequence"] in stream:
                    return None
                stream[trace["sequence"]] = key
        elif len(keys) == 1:
            streams[task, ""][1] = next(iter(keys))
        elif len(ordered) == len(keys) and set(ordered) == keys:
            streams[task, ""] = dict(enumerate(ordered, 1))
        else:
            return None
    result = {}
    for stream, positions in sorted(streams.items()):
        if set(positions) != set(range(1, len(positions) + 1)):
            return None
        result[stream] = [lookup[positions[i]] for i in range(1, len(positions) + 1)]
    return result


class Interventions:
    """Collect compact profiles during replay, before per-row targets are discarded."""

    def __init__(self, parent, scope):
        self.cases = parent["cases"]
        self.scope = scope
        self.profiles = {}
        self._ready = False

    def record(self, route_digest, rows, changes, recipe=None):
        if not route_digest or not changes:
            return
        if not self._ready:
            self.streams = _streams(self.cases, self.scope, rows)
            self._ready = True
        if not self.streams:
            return
        if any(
            not before[1] or row.get("selected_model") != before[1] or not after[1]
            for row, before, after in changes
        ):
            return
        targets = {request_key(row): after for row, _, after in changes}
        if len(targets) != len(changes) or not targets.keys() <= self.scope.keys():
            return
        policies = {
            lane["name"]: _hash(rule_replay.delivery_policy(lane))
            for lane in (recipe or {}).get("decisions", [])
        }
        first = []
        for (task, session), stream in self.streams.items():
            for step, row in enumerate(stream, 1):
                key = request_key(row)
                if key not in targets:
                    continue
                dest = targets[key]
                source = row.get("selected_model")
                first.append(
                    {
                        "task": task,
                        "session": session or None,
                        "step": step,
                        "request": key,
                        "from_model": source,
                        "to_model": dest[1],
                        "policy_sha256": policies.get(dest[0]),
                    }
                )
                break
        self.profiles[route_digest] = {"group": _hash(first), "first": first}


def annotate(pending, studied):
    """Count each new task once, even with several independent sessions."""
    seen = {_hash(entry) for profile in studied for entry in profile["first"]}
    for node, profile in pending:
        first = profile["first"]
        fresh = [entry for entry in first if _hash(entry) not in seen]
        node["exploration_coverage"].update(
            first_group=profile["group"],
            new_first_opportunities=len(fresh),
            new_first_tasks=len({entry["task"] for entry in fresh}),
        )

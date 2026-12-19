"""Observe the first changed delivery on each fixed development stream."""

import json
from collections import Counter, defaultdict

from recipe_lab.core.loop_evidence import digest
from recipe_lab.evidence import execution_usage
from recipe_lab.evidence.signal_evidence import request_key, tool_window
from recipe_lab.search import prefix_prior, rule_replay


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


def _calls(cases, scope):
    calls = {}
    for task, case in cases.items():
        for call in (case.get("usage") or {}).get("calls") or []:
            key = call.get("replay_id")
            if key in scope:
                calls[key] = call if key not in calls and scope[key] == task else None
    return calls


def _prompt(call):
    if not call or call.get("partial_usage"):
        return None
    fields = ["input_tokens"]
    if call.get("input_basis") == "excludes_cache":
        fields.extend(["cache_read_tokens", "cache_write_tokens"])
    elif call.get("input_basis") != "includes_cache":
        return None
    values = [call.get(field) for field in fields]
    if all(type(v) is int and v >= 0 for v in values):
        return sum(values)
    return None


def _price_delta(call, dest, cards, version):
    """Reprice identical observed usage, without predicting a new cache hit or output."""
    if _prompt(call) is None or call.get("unpriced_reason"):
        return None
    if any(field not in call for field in execution_usage.TOKEN_FIELDS) or any(
        value is not None and (type(value) is not int or value < 0)
        for value in (call[field] for field in execution_usage.TOKEN_FIELDS)
    ):
        return None
    costs = []
    for model in (call["model"], dest):
        rates = cards.get(model, {}).get("pricing")
        if (
            not isinstance(rates, dict)
            or not {"prompt_per_1m", "completion_per_1m"} <= rates.keys()
        ):
            return None
        charge = execution_usage.estimate_charge(call, rates, version)
        if charge is None:
            return None
        costs.append(charge)
    old, new = costs
    if old["currency"] != new["currency"]:
        return None
    return old["currency"], new["amount"] - old["amount"]


def _switches(models, strong):
    if not all(models):
        return None, None
    switches = longest = run = 0
    previous = None
    for model in models:
        switches += int(previous is not None and previous != model)
        run = run + 1 if model == strong else 0
        longest = max(longest, run)
        previous = model
    return switches, longest


class Interventions:
    """Collect compact profiles during replay, before per-row targets are discarded."""

    def __init__(self, parent, scope, doc=None):
        self.cases = parent["cases"]
        self.scope = scope
        self.strong = parent["strong_model"]
        self.version = parent["config_sha256"]
        self.cards = prefix_prior.model_limits(doc or {})
        self.calls = _calls(self.cases, scope)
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
        self.profiles[route_digest] = {
            "group": _hash(first),
            "first": first,
            "cost": self._cost(changes, targets),
        }

    def _transitions(self, targets):
        before = after = longest = 0
        for stream in self.streams.values():
            old = [row.get("selected_model") for row in stream]
            new = [
                targets.get(request_key(row), (None, model))[1]
                for row, model in zip(stream, old, strict=True)
            ]
            baseline, _ = _switches(old, self.strong)
            candidate, run = _switches(new, self.strong)
            if baseline is None or candidate is None:
                return None, None
            before += baseline
            after += candidate
            longest = max(longest, run)
        return after - before, longest

    def _cost(self, changes, targets):
        added, removed = Counter(), Counter()
        tokens = missing = passed = 0
        amounts = []
        for row, before, after in changes:
            key = request_key(row)
            task = self.scope[key]
            passed += int(self.cases[task]["correct"] is True)
            call = self.calls.get(key)
            if call and call.get("model") != before[1]:
                call = None
            if before[1] != after[1]:
                amounts.append(_price_delta(call, after[1], self.cards, self.version))
                if after[1] == self.strong:
                    added[task] += 1
                    value = _prompt(call)
                    missing += int(value is None)
                    tokens += value or 0
                elif before[1] == self.strong:
                    removed[task] += 1
        price = None
        if amounts and all(amounts) and len({currency for currency, _ in amounts}) == 1:
            price = {
                "currency": amounts[0][0],
                "added": sum(max(0, delta) for _, delta in amounts),
                "net": sum(delta for _, delta in amounts),
            }
        switches, longest = self._transitions(targets)
        return {
            "added_strong_calls": sum(added.values()),
            "removed_strong_calls": sum(removed.values()),
            "added_strong_by_task": dict(sorted(added.items())),
            "added_strong_on_passed_tasks": sum(
                n for task, n in added.items() if self.cases[task]["correct"] is True
            ),
            "max_added_strong_per_task": max(added.values(), default=0),
            "passed_task_changes": passed,
            "added_strong_input_tokens": None if missing else tokens,
            "observed_added_strong_input_tokens": tokens,
            "unknown_input_calls": missing,
            "switch_delta": switches,
            "longest_strong_run": longest,
            "fixed_usage_price_delta": price,
        }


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

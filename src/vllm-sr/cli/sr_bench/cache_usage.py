"""Provider cache evidence, independent of billing normalization."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

CACHE_OBSERVATION_VERSION: str = "provider-cache-observation-v1"
CACHE_REPORTING_STATES: tuple[str, ...] = ("missing", "reported_zero", "positive")
CACHE_SNAPSHOT_MISMATCH: str = "cache_and_final_prompt_usage_differ"
CACHE_WRITE_CONFLICT: str = "Conflicting cache-write token usage"

# Native precedence: https://github.com/vllm-project/semantic-router/blob/a6d23eaff862a9d24dc10ccb778ad0618a839ef7/bench/cache_token_probe.py#L26-L37
CACHE_READ_PATHS: tuple[tuple[str, ...], ...] = (
    ("prompt_tokens_details", "cached_tokens"),
    ("input_tokens_details", "cached_tokens"),
    ("cached_tokens",),
    ("prompt_cache_hit_tokens",),
)
_HIT_FIELDS = (
    *(".".join(path) for path in CACHE_READ_PATHS),
    "cache_read_input_tokens",
)
_WRITE_FIELDS = (
    "cache_creation_input_tokens",
    *(
        f"{details}.{key}"
        for details in ("prompt_tokens_details", "input_tokens_details")
        for key in (
            "cache_write_tokens",
            "cache_creation_tokens",
            "created_cache_tokens",
        )
    ),
)


def _fields(raw: dict[str, Any], *paths: str) -> dict[str, Any]:
    """Return reported count fields, including explicit nulls but not absent paths."""
    fields = {}
    for path in paths:
        parent, _, key = path.rpartition(".")
        source = raw.get(parent) if parent else raw
        if isinstance(source, dict) and key in source:
            fields[path] = source[key]
    return fields


def _agreed_count(values: Iterable[object]) -> tuple[int | None, str | None]:
    count: int | None = None
    conflict = False
    for value in values:
        if type(value) is not int or value < 0:
            return None, "malformed"
        if count is not None and value != count:
            conflict = True
        count = value
    return (None, "conflicting") if conflict else (count, None)


def reported_token_counts(raw: object) -> tuple[int | None, int | None, str | None]:
    """Read equivalent count fields without using billing's alias precedence."""
    if not isinstance(raw, dict):
        return None, None, None
    prompt, prompt_issue = _agreed_count(
        _fields(raw, "prompt_tokens", "input_tokens").values()
    )
    output, output_issue = _agreed_count(
        _fields(raw, "completion_tokens", "output_tokens").values()
    )
    issue = (
        "malformed"
        if "malformed" in (prompt_issue, output_issue)
        else prompt_issue or output_issue
    )
    return prompt, output, issue


def reported_cache_write_tokens(raw: object) -> tuple[int | None, str | None]:
    """Require one count across both token-detail objects and the root write alias."""
    if not isinstance(raw, dict):
        return None, None
    if any(
        raw.get(name) is not None and not isinstance(raw[name], dict)
        for name in ("prompt_tokens_details", "input_tokens_details")
    ):
        return None, "malformed"
    return _agreed_count(_fields(raw, *_WRITE_FIELDS).values())


def _bucket_problem(counts: dict[str, int]) -> tuple[str, str] | None:
    prompt, hit, miss, write = (
        counts.get(key) for key in ("prompt", "hit", "miss", "write")
    )
    if prompt is not None:
        if hit is not None and hit > prompt:
            return "malformed", "cache_read_exceeds_prompt"
        # Misses include cache writes: hit + miss, not hit + miss + write, is the prompt.
        if hit is not None and miss is not None and hit + miss != prompt:
            return "conflicting", "cache_hit_miss_total_disagree"
        if (miss or 0) > prompt or (hit or 0) + (write or 0) > prompt:
            return "malformed", "Invalid token usage buckets"
    if miss is not None and (write or 0) > miss:
        return "malformed", "Invalid token usage buckets"
    return None


def _reconcile(
    retained: dict[str, int], reported: dict[str, int]
) -> dict[str, int] | None:
    """Combine explicit claims only. Omission neither overwrites nor asserts zero."""
    if any(
        key in retained and retained[key] != value for key, value in reported.items()
    ):
        return None
    combined = retained | reported
    return combined if _bucket_problem(combined) is None else None


def _prompt_usage(buckets: dict[str, int]) -> dict[str, int]:
    cached = buckets["hit"]
    written = buckets.get("write", 0)
    return {
        "input_tokens": buckets["prompt"] - cached - written,
        "cached_input_tokens": cached,
        "cache_write_tokens": written,
    }


@dataclass(frozen=True)
class _Snapshot:
    buckets: dict[str, int]
    output: int | None
    read_fields: dict[str, Any]
    problem: tuple[str, str] | None

    @classmethod
    def read(cls, raw: object) -> _Snapshot:
        if raw is None:
            return cls({}, None, {}, ("missing", "usage_missing"))
        if not isinstance(raw, dict):
            return cls({}, None, {}, ("malformed", "invalid_usage_object"))

        hits = _fields(raw, *_HIT_FIELDS)
        hit, hit_issue = _agreed_count(hits.values())
        # A billing alias can contradict a verified read, but cannot establish it.
        fields = {
            "usage." + path: value
            for path, value in hits.items()
            if path != "cache_read_input_tokens"
        }
        miss, miss_issue = _agreed_count(
            _fields(raw, "prompt_cache_miss_tokens").values()
        )
        write, write_issue = reported_cache_write_tokens(raw)
        prompt, output, count_issue = reported_token_counts(raw)
        buckets = {
            k: v
            for k, v in (
                ("prompt", prompt),
                ("hit", hit),
                ("miss", miss),
                ("write", write),
            )
            if v is not None
        }

        if "malformed" in (count_issue, miss_issue):
            problem = ("malformed", "invalid_reported_token_count")
        elif "malformed" in (hit_issue, write_issue):
            problem = ("malformed", "invalid_cache_field")
        elif count_issue:
            problem = (count_issue, "reported_token_aliases_disagree")
        elif hit_issue:
            problem = (hit_issue, "cache_read_aliases_disagree")
        elif write_issue:
            problem = (write_issue, CACHE_WRITE_CONFLICT)
        else:
            problem = _bucket_problem(buckets)
        return cls(buckets, output, fields, problem)

    def observation(self) -> dict[str, Any]:
        fields = self.read_fields
        observation: dict[str, Any] = {
            "version": CACHE_OBSERVATION_VERSION,
            "scope": "response_usage",
            "field_present": bool(fields),
            "source": None,
            "sources": list(fields),
            "values": {k: v if type(v) is int else None for k, v in fields.items()},
            "qualification": "missing",
            "state": "missing",
            "cached_tokens": None,
            "usage": None,
            "reasons": [],
        }
        source = next((name for name in fields if name != "usage.cached_tokens"), None)
        if self.problem:
            qualification, reason = self.problem
        elif not fields:
            qualification, reason = "missing", "cache_field_missing"
        elif not source:
            qualification, reason = "unqualified", "unverified_legacy_cache_field"
        else:
            cached = self.buckets["hit"]
            observation.update(
                source=source,
                cached_tokens=cached,
                state="positive" if cached else "reported_zero",
            )
            if "prompt" in self.buckets:
                usage = _prompt_usage(self.buckets)
                if self.output is not None:
                    return {
                        **observation,
                        "qualification": "qualified",
                        "usage": {**usage, "output_tokens": self.output},
                    }
                observation["prompt_usage"] = usage
            return {
                **observation,
                "qualification": "incomplete",
                "reasons": ["incomplete_usage"],
            }
        return {
            **observation,
            "qualification": qualification,
            "state": "missing" if qualification == "missing" else None,
            "reasons": [reason],
        }


def observe_cache_usage(raw: object) -> dict[str, Any]:
    return _Snapshot.read(raw).observation()


class CacheUsageStream:
    """Keep the selected wire observation and bounded evidence from all usage events."""

    def __init__(self) -> None:
        self._latest = observe_cache_usage(None)
        self._counts: dict[str, int] = {}
        self._issues: dict[str, int] = {}
        self._has_prompt_receipt = False
        self._index = 0

    def observe(self, raw: object) -> None:
        snapshot = _Snapshot.read(raw)
        observed = snapshot.observation()
        qualification = observed["qualification"]
        if snapshot.problem is None:
            combined = _reconcile(self._counts, snapshot.buckets)
            if combined is None:
                qualification = "conflicting"
            else:
                self._counts = combined
        if qualification in {"malformed", "conflicting", "unqualified"}:
            self._issues[qualification] = self._issues.get(qualification, 0) + 1
        # A cache-bearing event must establish its own prompt denominator.
        if observed["source"] is not None and "prompt" in snapshot.buckets:
            self._has_prompt_receipt = True
        if observed["field_present"] or not self._latest["field_present"]:
            self._latest = {**observed, "usage_event_index": self._index}
        self._index += 1

    def receipt(self) -> dict[str, Any]:
        return {
            **self._latest,
            "event_issues": self._issues.copy(),
            **(
                {"stream_prompt_buckets": self._counts.copy()}
                if self._has_prompt_receipt
                else {}
            ),
        }


def _normalized_prompt_buckets(usage: object) -> dict[str, int] | None:
    if not isinstance(usage, dict):
        return None
    fresh, hit, write = (
        usage.get(key)
        for key in ("input_tokens", "cached_input_tokens", "cache_write_tokens")
    )
    if any(type(count) is not int or count < 0 for count in (fresh, hit, write)):
        return None
    return {"prompt": fresh + hit + write, "hit": hit, "write": write}


def _retained_buckets(observation: dict[str, Any]) -> dict[str, int] | None:
    if "stream_prompt_buckets" in observation:
        return observation["stream_prompt_buckets"]
    # Older provider observations describe only the selected event.
    usage = observation.get("usage") or observation.get("prompt_usage")
    if isinstance(usage, dict):
        return _normalized_prompt_buckets(usage)
    cached = observation.get("cached_tokens")
    return {"hit": cached} if cached is not None else {}


def final_cache_observation(call: dict[str, Any]) -> dict[str, Any] | None:
    """Reconcile saved evidence without rewriting the selected provider snapshot."""
    observation = call.get("provider_cache_observation")
    if not isinstance(observation, dict):
        return None

    def reject(qualification: str, reason: str) -> dict[str, Any]:
        return {
            **observation,
            "qualification": qualification,
            "state": None,
            "usage": None,
            "reasons": [*observation["reasons"], reason],
        }

    qualification = observation.get("qualification")
    if (
        observation.get("event_issues", {}).get("conflicting")
        and qualification != "conflicting"
    ):
        return reject("conflicting", CACHE_SNAPSHOT_MISMATCH)
    if qualification not in {"qualified", "incomplete"}:
        return observation
    retained = _retained_buckets(observation)
    if retained is None:
        return reject("malformed", "invalid_saved_prompt_usage")
    final = _Snapshot.read(call.get("raw_usage"))
    if final.problem and final.problem[0] != "missing":
        return reject(*final.problem)
    buckets = _reconcile(retained, final.buckets)
    saved_read = call.get("cache_read_usage")
    if (
        buckets is not None
        and "stream_prompt_buckets" not in observation
        and saved_read is not None
    ):
        read = _normalized_prompt_buckets(saved_read)
        if read is None:
            return reject("malformed", "invalid_saved_prompt_usage")
        # Billing recorded reads explicitly, but defaulted unreported writes to zero.
        if read["write"] == 0:
            del read["write"]
        buckets = _reconcile(buckets, read)
    if buckets is None:
        return reject("conflicting", CACHE_SNAPSHOT_MISMATCH)
    if "prompt" not in retained or "hit" not in retained or final.output is None:
        if qualification == "incomplete":
            return observation
        return reject("incomplete", "final_usage_counts_incomplete")
    return {
        **observation,
        "qualification": "qualified",
        "usage": {**_prompt_usage(buckets), "output_tokens": final.output},
        "reasons": [],
    }

from __future__ import annotations

import copy
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from itertools import product
from pathlib import Path
from typing import Any

import pytest
from cli.sr_bench.cache_usage import CacheUsageStream, final_cache_observation
from cli.sr_bench.engine import Engine
from cli.sr_bench.store import Store
from cli.sr_bench.transport import (
    CACHE_OBSERVATION_VERSION,
    normalize_usage,
    observe_cache_usage,
    usage_presence,
)
from test_sr_bench import Target, manifest, wait_run
from test_sr_bench import target as target  # noqa: PLC0414 - pytest fixture re-export


@pytest.mark.parametrize(
    "path",
    [
        "prompt_tokens",
        "input_tokens",
        "completion_tokens",
        "output_tokens",
        "cached_tokens",
        "prompt_cache_hit_tokens",
        "cache_read_input_tokens",
        "prompt_cache_miss_tokens",
        "cache_creation_input_tokens",
        *(
            f"{details}.{field}"
            for details in ("prompt_tokens_details", "input_tokens_details")
            for field in (
                "cached_tokens",
                "cache_write_tokens",
                "cache_creation_tokens",
                "created_cache_tokens",
            )
        ),
    ],
)
def test_null_count_is_not_an_omitted_count(path: str) -> None:
    raw: dict[str, Any] = {
        "prompt_tokens": 100,
        "input_tokens": 100,
        "completion_tokens": 3,
        "output_tokens": 3,
        "prompt_cache_hit_tokens": 40,
        "prompt_tokens_details": {"cached_tokens": 40},
    }
    parent, _, key = path.rpartition(".")
    fields = raw.setdefault(parent, {}) if parent else raw
    fields.pop(key, None)
    assert observe_cache_usage(raw)["qualification"] == "qualified"

    fields[key] = None
    observation = observe_cache_usage(raw)
    assert observation["qualification"] == "malformed"
    assert observation["usage"] is None


@pytest.mark.parametrize("layout", ["single", "split", "intermediate"])
@pytest.mark.parametrize("initial_write", [None, 0, 10])
def test_prompt_bucket_agreement_across_usage_snapshots(
    layout: str, initial_write: int | None
) -> None:
    anchor: dict[str, Any] = {
        "input_tokens": 100,
        "prompt_tokens_details": {"cached_tokens": 40},
        "completion_tokens": 3,
    }
    if initial_write is not None:
        anchor["prompt_tokens_details"]["cache_write_tokens"] = initial_write
    for prompt, hit, miss, write in product(
        (None, 100, 101), (None, 40, 41), (None, 60, 100), (None, 10, 0)
    ):
        later: dict[str, Any] = {
            key: value
            for key, value in (
                ("prompt_tokens", prompt),
                ("prompt_cache_hit_tokens", hit),
                ("prompt_cache_miss_tokens", miss),
            )
            if value is not None
        }
        later["completion_tokens"] = 7
        if write is not None:
            later["input_tokens_details"] = {"created_cache_tokens": write}
        events = [{**anchor, **later}] if layout == "single" else [anchor, later]
        if layout == "intermediate":
            events.append({**anchor, "completion_tokens": 7})
        stream = CacheUsageStream()
        for event in events:
            stream.observe(event)
        observation = final_cache_observation(
            {"raw_usage": events[-1], "provider_cache_observation": stream.receipt()}
        )
        matches = (
            prompt in (None, 100)
            and hit in (None, 40)
            and miss in (None, 60)
            and (initial_write is None or write in (None, initial_write))
        )
        assert observation is not None
        assert observation["qualification"] == (
            "qualified" if matches else "conflicting"
        ), events
        if matches:
            written = write if write is not None else (initial_write or 0)
            assert observation["usage"] == {
                "input_tokens": 60 - written,
                "cached_input_tokens": 40,
                "cache_write_tokens": written,
                "output_tokens": 7,
            }, events


@pytest.mark.parametrize("cached", [0, 40])
@pytest.mark.parametrize("write_in_primary", [False, True])
def test_verified_aliases_are_one_observation_without_changing_accounting(
    cached: int,
    write_in_primary: bool,
) -> None:
    raw: dict[str, Any] = {
        "prompt_tokens": 100,
        "input_tokens": 100,
        "completion_tokens": 5,
        "output_tokens": 5,
        "prompt_tokens_details": {"cached_tokens": cached},
        "input_tokens_details": {"cached_tokens": cached, "created_cache_tokens": 10},
        "prompt_cache_hit_tokens": cached,
        "prompt_cache_miss_tokens": 100 - cached,
    }
    if write_in_primary:
        raw["prompt_tokens_details"]["cache_write_tokens"] = 10
        raw["cache_creation_input_tokens"] = 10
    before = copy.deepcopy(raw)
    accounting = normalize_usage(raw)
    assert accounting["cache_write_tokens"] == (10 if write_in_primary else 0)
    presence = usage_presence(raw)
    observation = observe_cache_usage(raw=raw)
    assert observation["version"] == CACHE_OBSERVATION_VERSION
    assert observation["qualification"] == "qualified"
    assert observation["source"] == "usage.prompt_tokens_details.cached_tokens"
    assert observation["cached_tokens"] == cached
    assert observation["usage"] == {
        "input_tokens": 90 - cached,
        "cached_input_tokens": cached,
        "cache_write_tokens": 10,
        "output_tokens": 5,
    }
    assert raw == before
    assert normalize_usage(raw) == accounting
    assert usage_presence(raw) == presence


@pytest.mark.parametrize(
    "fields",
    [
        {"input_tokens": 200, "prompt_tokens_details": {"cached_tokens": 40}},
        {"output_tokens": 6, "prompt_tokens_details": {"cached_tokens": 40}},
        {"prompt_tokens_details": {"cached_tokens": 40}, "prompt_cache_hit_tokens": 41},
        {
            "prompt_tokens_details": {"cached_tokens": 40},
            "input_tokens_details": {"cached_tokens": 41},
        },
        {"prompt_tokens_details": {"cached_tokens": 40}, "cached_tokens": 41},
        {"prompt_cache_hit_tokens": 40, "cache_read_input_tokens": 41},
        {
            "prompt_tokens_details": {"cached_tokens": 40},
            "input_tokens_details": {"cache_write_tokens": 10},
            "cache_creation_input_tokens": 20,
        },
        {"prompt_cache_hit_tokens": 40, "prompt_cache_miss_tokens": 61},
    ],
)
def test_conflicting_cache_evidence_never_selects_a_convenient_alias(
    fields: dict[str, Any],
) -> None:
    raw = {"prompt_tokens": 100, "completion_tokens": 5, **fields}
    observation = observe_cache_usage(raw=raw)
    assert observation["qualification"] == "conflicting"
    assert observation["state"] is None
    assert observation["cached_tokens"] is None
    assert observation["usage"] is None
    assert observation["reasons"]


@pytest.mark.parametrize(
    "raw",
    [
        {
            "prompt_tokens": 100,
            "input_tokens": None,
            "completion_tokens": 3,
            "prompt_cache_hit_tokens": 40,
        },
        {
            "prompt_tokens": 100,
            "completion_tokens": 1,
            "output_tokens": True,
            "prompt_cache_hit_tokens": 0,
        },
        {"prompt_tokens": "100", "prompt_cache_hit_tokens": 40},
        {"prompt_tokens": 20, "prompt_cache_hit_tokens": 40},
        {
            "prompt_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 40},
            "input_tokens_details": {"created_cache_tokens": 80},
        },
        {
            "prompt_tokens": 100,
            "completion_tokens": 3,
            "prompt_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 1},
            "input_tokens_details": {"created_cache_tokens": True},
        },
        {"completion_tokens": -1, "prompt_cache_hit_tokens": 40},
        {
            "prompt_tokens": 100,
            "prompt_cache_hit_tokens": 40,
            "cache_read_input_tokens": None,
        },
        {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "prompt_cache_hit_tokens": 40,
            "prompt_cache_miss_tokens": "60",
        },
        {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 40},
            "prompt_cache_hit_tokens": False,
        },
        {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "prompt_tokens_details": "invalid",
            "prompt_cache_hit_tokens": 40,
        },
    ],
)
def test_malformed_partial_and_duplicate_values_remain_malformed(
    raw: dict[str, Any],
) -> None:
    observation = observe_cache_usage(raw=raw)
    assert observation["qualification"] == "malformed"
    assert observation["usage"] is None
    assert observation["reasons"]


@pytest.mark.parametrize("missing", ["prompt_tokens", "completion_tokens"])
def test_partial_usage_keeps_known_cache_value_without_qualified_totals(
    missing: str,
) -> None:
    raw = {
        "prompt_tokens": 100,
        "completion_tokens": 5,
        "prompt_tokens_details": {"cached_tokens": 40},
    }
    raw.pop(missing)
    observation = observe_cache_usage(raw=raw)
    assert observation["field_present"] is True
    assert observation["cached_tokens"] == 40
    assert observation["state"] == "positive"
    assert observation["qualification"] == "incomplete"
    assert observation["usage"] is None
    assert normalize_usage(raw) is None


@pytest.mark.parametrize("cached", [0, 40])
def test_legacy_root_value_is_only_raw_compatibility_evidence(cached: int) -> None:
    raw = {"prompt_tokens": 100, "completion_tokens": 5, "cached_tokens": cached}
    observation = observe_cache_usage(raw=raw)
    assert observation["field_present"] is True
    assert observation["values"] == {"usage.cached_tokens": cached}
    assert observation["qualification"] == "unqualified"
    assert observation["cached_tokens"] is None
    assert observation["usage"] is None
    assert normalize_usage(raw)["cached_input_tokens"] == 0
    assert usage_presence(raw) == (False, False)


@pytest.mark.parametrize(
    ("events", "qualification", "cached", "cost"),
    [
        (
            [
                {
                    "prompt_tokens": 100,
                    "input_tokens": 200,
                    "completion_tokens": 5,
                    "output_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 40},
                }
            ],
            "conflicting",
            40,
            0.000079,
        ),
        (
            [{"prompt_tokens": 100, "completion_tokens": 5}],
            "missing",
            0,
            0.000115,
        ),
        (
            [
                {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "prompt_cache_hit_tokens": 40,
                }
            ],
            "qualified",
            0,
            0.000115,
        ),
        (
            [{"prompt_tokens": 100, "completion_tokens": 5, "cached_tokens": 40}],
            "unqualified",
            0,
            0.000115,
        ),
        (
            [
                {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "prompt_tokens_details": {"cached_tokens": 40},
                    "prompt_cache_hit_tokens": 41,
                }
            ],
            "conflicting",
            40,
            0.000079,
        ),
        (
            [
                {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "prompt_cache_hit_tokens": "40",
                },
                {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "prompt_tokens_details": {"cached_tokens": 40},
                },
            ],
            "qualified",
            40,
            0.000079,
        ),
        (
            [{"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 40}}],
            "incomplete",
            None,
            None,
        ),
    ],
)
def test_context_saves_response_observations_without_repricing_binary_calls(
    tmp_path: Path,
    target: ThreadingHTTPServer,
    events: list[dict[str, Any]],
    qualification: str,
    cached: int | None,
    cost: float | None,
) -> None:
    target.usage_events = events
    store = Store(tmp_path)
    engine = Engine(store)
    run = engine.start(manifest(target, cost_policy="capability_only"))
    try:
        assert wait_run(store, run["id"])["status"] == "completed"
        call = store.calls(run["id"])[0]
        observation = call["provider_cache_observation"]
        assert call["response_status"] == HTTPStatus.OK
        assert observation["qualification"] == qualification
        assert call["raw_usage"] == events[-1]
        assert call["usage"] == normalize_usage(events[-1])
        assert call["cache_read_reported"] == any(
            usage_presence(raw)[0] for raw in events
        )
        if cached is None:
            assert call["usage"] is None
            assert call["cost_usd"] is None
        else:
            assert call["usage"]["cached_input_tokens"] == cached
            assert call["cost_usd"] == pytest.approx(cost)
        if len(events) > 1:
            assert observation["event_issues"] == {"malformed": 1}
        streams = list((store.root / "runs" / run["id"]).glob("*/*.sse"))
        assert len(streams) == 1
        text = streams[0].read_text()
        assert all(
            json_fragment in text
            for json_fragment in ('"prompt_tokens": 100', '"usage":')
        )
        assert store.results(run["id"])[0]["correct"] is True
    finally:
        engine.threads[run["id"]].join(timeout=5)
        assert not engine.threads[run["id"]].is_alive()
        store.db.close()


class FailedTarget(Target):
    def do_POST(self) -> None:  # noqa: N802 - HTTP handler callback
        self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)


def test_failed_http_response_retains_the_fault_branch_status_contract(
    tmp_path: Path, target: ThreadingHTTPServer
) -> None:
    target.RequestHandlerClass = FailedTarget
    store = Store(tmp_path)
    engine = Engine(store)
    run = engine.start(manifest(target, cost_policy="capability_only"))
    try:
        assert wait_run(store, run["id"])["status"] == "failed"
        call = store.calls(run["id"])[0]
        assert call["status"] == "failed"
        assert call["response_status"] == HTTPStatus.SERVICE_UNAVAILABLE
        assert call["usage"] is None
        assert call["provider_cache_observation"]["cached_tokens"] is None
    finally:
        engine.threads[run["id"]].join(timeout=5)
        assert not engine.threads[run["id"]].is_alive()
        store.db.close()

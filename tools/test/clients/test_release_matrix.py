"""A staged release beside the last stable one, judged row by row without Docker."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import client_matrix as matrix
import pytest
import release_matrix as release

ROUTER = {"artifact": "vllm-sr", "image_id": "sha256:1", "sha256": "2"}
STREAM_ERROR_MESSAGE = "upstream streamed tool arguments are not a JSON object"


def row(name: str) -> matrix.Row:
    [found] = [row for row in (*matrix.ROWS, *matrix.CONTROLS) if row.name == name]
    return found


def relayed(row: matrix.Row) -> dict[str, Any]:
    """What a pinned client reads from a Router that relays the row's capture."""
    observation: dict[str, Any] = {
        "client_version": row.client.pinned_version,
        "runtime": "python 3.12.16",
    }
    expected = row.backend.expected(row.operation)
    if row.control and row.operation == matrix.STREAMED_TOOL_CALL:
        code = matrix.ROUTER_STREAM_ERROR
        observation["error"] = {
            "class": "APIError",
            "code": code,
            "message": STREAM_ERROR_MESSAGE,
        }
    elif row.operation == matrix.BUFFERED_CHAT:
        observation.update(
            content=expected.content, finish_reason=expected.finish_reason
        )
    else:
        call = {
            "id": "call_1",
            "name": expected.tool_name,
            "arguments": expected.tool_arguments,
        }
        observation.update(finish_reason=expected.finish_reason, tool_calls=[call])
    return observation


def ran(
    version: str,
    changed: dict[str, dict[str, Any]],
    dropped: tuple[str, ...] = (),
    unstarted: tuple[str, ...] = (),
) -> release.Release:
    """A release whose run recorded every row but the dropped ones, as relayed or changed.

    An unstarted row's client could not start, and the run records it as the matrix does.
    """
    results = []
    for each in (*matrix.ROWS, *matrix.CONTROLS):
        if each.name in dropped:
            continue
        if each.name in unstarted:
            client = replace(each.client, command=("/nonexistent/node",))
            results.append(
                matrix.run(replace(each, client=client), "http://127.0.0.1:9")
            )
            continue
        observation = {**relayed(each), **changed.get(each.name, {})}
        problems = tuple(matrix.problems(each, observation))
        results.append(matrix.Result(each, observation, problems))
    image = f"{release.ROUTER_IMAGE}:v{version}"
    return release.Release(
        version,
        wheel={"file": f"vllm_sr-{version}-py3-none-any.whl", "router_image": image},
        report=matrix.report(results, ROUTER),
    )


def changes(comparison: dict[str, Any]) -> dict[str, str]:
    return {
        entry["row"]: entry["change"]
        for entry in comparison["rows"] + comparison["controls"]
        if entry["change"] != "unchanged"
    }


def reasons(comparison: dict[str, Any]) -> dict[str, str]:
    return {
        entry["row"]: entry["reason"]
        for entry in comparison["rows"] + comparison["controls"]
        if "reason" in entry
    }


def test_the_baseline_is_the_last_stable_release_below_the_candidate() -> None:
    published = ["0.4.0", "0.5.0", "0.5.1.dev20261201", "0.6.0rc1", "0.9.0", "0.10.0"]
    assert release.last_stable_release(published, "0.6.0") == "0.5.0"
    assert release.last_stable_release(published, "0.6.0rc1") == "0.5.0"
    assert release.last_stable_release(published, "0.11.0") == "0.10.0"
    assert release.last_stable_release(published, "0.4.0") is None


def test_rows_change_only_between_like_client_versions() -> None:
    lost_arguments = {"tool_calls": [{"id": "call_1", "name": "get_weather"}]}
    passed_through = {"error": None, "tool_calls": lost_arguments["tool_calls"]}
    streamed_control = (
        "openai-node/openrouter-malformed-tool-arguments/streamed-tool-call"
    )
    candidate = ran(
        "0.6.0", {"openai-python/openrouter/streamed-tool-call": lost_arguments}
    )
    baseline = ran(
        "0.5.0",
        {
            "openai-node/ollama/streamed-tool-call": lost_arguments,
            "openai-node/openrouter/buffered-chat": {"client_version": "7.80.0"},
            streamed_control: passed_through,
        },
    )

    comparison = release.compare(candidate, baseline)

    assert changes(comparison) == {
        "openai-python/openrouter/streamed-tool-call": "regressed",
        "openai-node/ollama/streamed-tool-call": "fixed",
        "openai-node/openrouter/buffered-chat": "not_compared",
        streamed_control: "fixed",
    }
    assert not release.candidate_passed(comparison)
    summary = release.markdown(comparison)
    assert "- `openai-python/openrouter/streamed-tool-call`: arguments" in summary
    assert (
        f"CLIENT_MATRIX_ROUTER_IMAGE={release.ROUTER_IMAGE}:v0.6.0 "
        "CLIENT_MATRIX_ROW='openai-python/openrouter/streamed-tool-call'"
    ) in summary


def test_a_row_without_a_client_version_compares_with_nothing() -> None:
    node = tuple(
        each.name
        for each in (*matrix.ROWS, *matrix.CONTROLS)
        if each.client.name == "openai-node"
    )
    chat = "openai-node/ollama/buffered-chat"

    neither = release.compare(
        ran("0.6.0", {}, unstarted=node), ran("0.5.0", {}, unstarted=node)
    )
    candidate_only = release.compare(
        ran("0.6.0", {}, unstarted=(chat,)), ran("0.5.0", {})
    )
    baseline_only = release.compare(
        ran("0.6.0", {}), ran("0.5.0", {}, unstarted=(chat,))
    )

    assert changes(neither) == dict.fromkeys(node, "not_compared")
    assert reasons(neither) == dict.fromkeys(
        node, "the candidate and the baseline recorded no client version"
    )
    assert "0 regressed, 0 fixed, 6 unchanged, 6 not compared" in (
        release.markdown(neither)
    )
    assert reasons(candidate_only) == {chat: "the candidate recorded no client version"}
    assert reasons(baseline_only) == {chat: "the baseline recorded no client version"}
    assert release.candidate_passed(baseline_only)


def test_a_row_the_run_did_not_record_fails_the_candidate() -> None:
    node = tuple(
        each.name
        for each in (*matrix.ROWS, *matrix.CONTROLS)
        if each.client.name == "openai-node"
    )
    candidate = ran("0.6.0", {}, dropped=node)

    comparison = release.compare(candidate, None)

    assert sorted(entry["row"] for entry in release.broken(comparison)) == sorted(node)
    assert not release.candidate_passed(comparison)
    assert "6 of 12 rows and controls had the result they must have" in (
        release.markdown(comparison)
    )


def test_pytest_and_the_report_must_agree() -> None:
    held = ran("0.6.0", {}).report
    one_broken = ran(
        "0.6.0", {"openai-python/ollama/buffered-chat": {"content": "Hi"}}
    ).report
    one_missing = ran("0.6.0", {}, dropped=("openai-node/ollama/buffered-chat",)).report

    assert release.disagreement(held, 0) is None
    assert release.disagreement(one_broken, 1) is None
    assert release.disagreement(one_missing, 1) is None
    assert release.disagreement(held, 1) == (
        "pytest failed a case that the report records as held"
    )
    for report in (one_broken, one_missing):
        assert release.disagreement(report, 0) == (
            "pytest passed every case it ran, but the report lacks or did not "
            "hold 1 of the 12 rows and controls"
        )
    assert release.disagreement(held, 2) == (
        "pytest exited 2 before it judged every case"
    )
    candidate = ran("0.6.0", {})
    candidate.problem = release.disagreement(held, 1)
    assert not release.candidate_passed(release.compare(candidate, None))


def test_a_streamed_control_holds_only_on_the_routers_stream_error() -> None:
    streamed = row(
        "openai-python/openrouter-malformed-tool-arguments/streamed-tool-call"
    )
    other_error = {
        "error": {"class": "APIError", "code": "upstream_error", "message": "boom"}
    }
    unpinned = {"client_version": "3.70.0"}

    for observed, held in (({}, True), (other_error, False), (unpinned, False)):
        observation = {**relayed(streamed), **observed}
        result = matrix.Result(
            streamed, observation, tuple(matrix.problems(streamed, observation))
        )
        assert result.held is held, observed

    comparison = release.compare(ran("0.6.0", {streamed.name: other_error}), None)
    assert [entry["row"] for entry in release.broken(comparison)] == [streamed.name]
    assert (
        f"- `{streamed.name}`: want the client to raise invalid_stream_tool_arguments; "
        "the client raised APIError (upstream_error): boom"
    ) in release.markdown(comparison)


def test_a_client_that_cannot_answer_fails_its_row() -> None:
    chat = row("openai-python/ollama/buffered-chat")
    for command, problem in (
        (("/nonexistent/node",), "openai-python could not start: "),
        ((sys.executable, "-c", "print('no JSON')"), "openai-python wrote no JSON: "),
    ):
        client = replace(chat.client, command=command)
        result = matrix.run(replace(chat, client=client), "http://127.0.0.1:9")
        assert not result.held
        assert result.problems[0].startswith(problem), result.problems


def test_a_baseline_that_did_not_run_leaves_the_verdict_to_the_candidate() -> None:
    candidate = ran("0.6.0", {})
    baseline = release.Release("0.5.0", problem="docker pull failed: denied")

    comparison = release.compare(candidate, baseline)

    assert {
        entry["change"] for entry in comparison["rows"] + comparison["controls"]
    } == {"not_compared"}
    assert release.candidate_passed(comparison)
    assert "Not compared with vllm-sr 0.5.0: docker pull failed: denied" in (
        release.markdown(comparison)
    )


def test_a_wheel_that_starts_another_image_runs_no_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = tmp_path / "vllm_sr-0.6.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    monkeypatch.setattr(
        release, "wheel_router_image", lambda _wheel: f"{release.ROUTER_IMAGE}:latest"
    )
    monkeypatch.setattr(
        release, "run_matrix", lambda *_args: pytest.fail("the matrix ran")
    )

    candidate = release.check_release(
        wheel, tmp_path / "candidate", image="semantic-router-ci/vllm-sr:abc"
    )

    assert candidate.problem == (
        f"the wheel starts {release.ROUTER_IMAGE}:latest, "
        f"not its release's Router image {release.ROUTER_IMAGE}:v0.6.0"
    )
    assert not release.candidate_passed(release.compare(candidate, None))

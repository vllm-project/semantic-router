"""A staged release beside the last stable one, compared row by row without Docker."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import release_matrix as release

PYTHON = "openai-python"
NODE = "openai-node"


def record(row: str, result: str, version: str = "3.76.1", **extra: Any) -> dict:
    client, backend, operation = row.split("/")
    return {
        "row": row,
        "client": client,
        "client_package": "openai",
        "client_version": version,
        "client_runtime": "python 3.12.16",
        "backend": backend,
        "backend_provider": backend,
        "operation": operation,
        "obtained": "replayed",
        "result": result,
        "problems": [] if result == "passed" else [f"{row} broke"],
        **extra,
    }


def ran(version: str, rows: list[dict], controls: list[dict]) -> release.Release:
    image = f"{release.ROUTER_IMAGE}:v{version}"
    return release.Release(
        version,
        wheel={"file": f"vllm_sr-{version}-py3-none-any.whl", "router_image": image},
        report={
            "router": {"artifact": image, "image_id": "sha256:1", "sha256": "2"},
            "rows": rows,
            "controls": controls,
        },
    )


def test_the_baseline_is_the_last_stable_release_below_the_candidate() -> None:
    published = ["0.4.0", "0.5.0", "0.5.1.dev20261201", "0.6.0rc1", "0.9.0", "0.10.0"]
    assert release.last_stable_release(published, "0.6.0") == "0.5.0"
    assert release.last_stable_release(published, "0.6.0rc1") == "0.5.0"
    assert release.last_stable_release(published, "0.11.0") == "0.10.0"
    assert release.last_stable_release(published, "0.4.0") is None


def test_rows_change_only_between_like_client_versions() -> None:
    streamed = f"{NODE}/openrouter-malformed-tool-arguments/streamed-tool-call"
    candidate = ran(
        "0.6.0",
        [
            record(f"{PYTHON}/ollama/buffered-chat", "passed"),
            record(f"{PYTHON}/openrouter/streamed-tool-call", "failed"),
            record(f"{NODE}/ollama/streamed-tool-call", "passed"),
            record(f"{NODE}/openrouter/buffered-chat", "passed"),
        ],
        [record(streamed, "failed", expected_result="failed")],
    )
    baseline = ran(
        "0.5.0",
        [
            record(f"{PYTHON}/ollama/buffered-chat", "passed"),
            record(f"{PYTHON}/openrouter/streamed-tool-call", "passed"),
            record(f"{NODE}/ollama/streamed-tool-call", "failed"),
            record(f"{NODE}/openrouter/buffered-chat", "failed", version="7.80.0"),
        ],
        [record(streamed, "passed", expected_result="failed")],
    )

    comparison = release.compare(candidate, baseline)

    changes = {
        entry["row"]: entry["change"]
        for entry in comparison["rows"] + comparison["controls"]
    }
    assert changes == {
        f"{PYTHON}/ollama/buffered-chat": "unchanged",
        f"{PYTHON}/openrouter/streamed-tool-call": "regressed",
        f"{NODE}/ollama/streamed-tool-call": "fixed",
        f"{NODE}/openrouter/buffered-chat": "not_compared",
        streamed: "fixed",
    }
    assert comparison["rows"][3]["reason"] == "the baseline ran openai 7.80.0"
    assert not release.candidate_passed(comparison)
    summary = release.markdown(comparison)
    assert f"- `{PYTHON}/openrouter/streamed-tool-call`: {PYTHON}" in summary
    assert (
        f"CLIENT_MATRIX_ROUTER_IMAGE={release.ROUTER_IMAGE}:v0.6.0 "
        f"CLIENT_MATRIX_ROW='{PYTHON}/openrouter/streamed-tool-call'"
    ) in summary


def test_a_baseline_that_did_not_run_leaves_the_verdict_to_the_candidate() -> None:
    candidate = ran(
        "0.6.0",
        [record(f"{PYTHON}/ollama/buffered-chat", "passed")],
        [
            record(
                f"{PYTHON}/openrouter-malformed-tool-arguments/streamed-tool-call",
                "failed",
                expected_result="failed",
            )
        ],
    )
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
        wheel, tmp_path / "candidate", None, image="semantic-router-ci/vllm-sr:abc"
    )

    assert candidate.problem == (
        f"the wheel starts {release.ROUTER_IMAGE}:latest, "
        f"not its release's Router image {release.ROUTER_IMAGE}:v0.6.0"
    )
    assert not release.candidate_passed(release.compare(candidate, None))

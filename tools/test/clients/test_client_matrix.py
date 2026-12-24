"""Each pinned OpenAI client reaches the Router on every row, one case per row."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import client_matrix as matrix
import pytest

ROUTER_STREAM_ERROR = "invalid_stream_tool_arguments"
RESULTS: list[matrix.Result] = []


@pytest.fixture(scope="module")
def router_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    image = os.environ.get("CLIENT_MATRIX_ROUTER_IMAGE")
    router: matrix.RouterBinary | matrix.RouterImage = (
        matrix.RouterImage(image)
        if image
        else matrix.RouterBinary(
            Path(
                os.environ.get("CLIENT_MATRIX_ROUTER", matrix.ROOT / "bin/router")
            ).resolve()
        )
    )
    identity = router.identity()
    report = os.environ.get("CLIENT_MATRIX_REPORT")
    if report:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
    log = (
        Path(report).with_suffix(".router.log")
        if report
        else tmp_path_factory.mktemp("router") / "router.log"
    )
    backends = (*matrix.BACKENDS, matrix.MALFORMED_TOOL_ARGUMENTS)
    with router.serve(backends, log) as url:
        yield url
    if report:
        evidence = matrix.report(RESULTS, identity)
        Path(report).write_text(json.dumps(evidence, indent=2) + "\n")


def run(row: matrix.Row, router_url: str) -> matrix.Result:
    result = matrix.run(row, router_url)
    RESULTS.append(result)
    return result


@pytest.mark.parametrize("row", matrix.ROWS, ids=lambda row: row.name)
def test_row(row: matrix.Row, router_url: str) -> None:
    result = run(row, router_url)
    if not result.passed:
        pytest.fail(result.summary(), pytrace=False)


@pytest.mark.parametrize("client", matrix.CLIENTS, ids=lambda client: client.name)
def test_malformed_tool_arguments_fail_only_the_streamed_row(
    client: matrix.Client, router_url: str
) -> None:
    backend = matrix.MALFORMED_TOOL_ARGUMENTS
    buffered = run(matrix.Row(client, backend, matrix.BUFFERED_CHAT), router_url)
    streamed = run(matrix.Row(client, backend, matrix.STREAMED_TOOL_CALL), router_url)
    if not buffered.passed:
        pytest.fail(buffered.summary(), pytrace=False)
    if streamed.error_code != ROUTER_STREAM_ERROR:
        pytest.fail(
            f"want the client to raise {ROUTER_STREAM_ERROR}; {streamed.summary()}",
            pytrace=False,
        )

"""No production models or NPU are needed for the regression gate tests."""

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import single_card_perf as perf


def options(order="ABBA"):
    return argparse.Namespace(atol=1e-6, order=order, p50_limit=3, p95_limit=5)


def runs(times):
    return [
        {
            "identity": {"device": "npu:0", "samples": 20, "width": 1},
            "answers": [
                {"answers": {"q": {"noul": 0.4999999}}, "usage": {"input_tokens": 4}}
            ],
            "startup_s": 1,
            "request_phases_ms": [
                [{"tokenize": 2, "queue": 1, "forward": 90, "post": 1}]
                for _ in range(20)
            ],
            "group_ms": [value] * 20,
            "peak_bytes": 128,
        }
        for value in times
    ]


def test_nearest_rank_and_group_throughput():
    stats = perf.summary(list(range(1, 21)), 4)
    assert stats["p50_ms"] == 10.5 and stats["p95_ms"] == 19
    assert stats["requests_per_second"] == pytest.approx(4000 / 10.5)


@pytest.mark.parametrize("order", ["ABBA", "BAAB"])
def test_increases_and_peak_trigger_review(order):
    data = runs([100 if tag == "A" else 108 for tag in order])
    data[order.index("B")]["peak_bytes"] += 1
    result = perf.compare(data, options(order))
    assert result["changes"]["p95_ms"]["paired_pct"] == pytest.approx([8, 8])
    assert result["review"] == ["p50_ms", "p95_ms", "peak_bytes"]


def test_noisy_controls_cannot_pass_on_pooled_median_alone():
    result = perf.compare(runs([100, 100, 100, 110]), options())
    assert result["A"]["p50_ms"] > result["B"]["p50_ms"]
    assert result["review"] == ["p50_ms", "p95_ms"]


def test_rejects_different_inputs_partial_runs_and_threshold_changes():
    data = runs([100] * 4)
    assert not perf.compare(data, options())["review"]
    for field, replacement in [
        ("identity", {"width": 2}),
        ("group_ms", [1] * 19),
        ("group_ms", [float("nan")] * 20),
        (
            "answers",
            [{"answers": {"q": {"noul": 0.5000001}}, "usage": {"input_tokens": 4}}],
        ),
        ("request_phases_ms", [[]] * 20),
        ("peak_bytes", 0),
    ]:
        changed = deepcopy(data)
        changed[2][field] = replacement
        with pytest.raises(ValueError):
            perf.compare(changed, options())


def test_records_a_real_group(qwen3_package, tmp_path):
    requests = tmp_path / "input.json"
    questions = {"u": {"type": "noul", "instructions": "Is it urgent?"}}
    requests.write_text(
        json.dumps(
            [
                {"state": "Please help", "questions": questions},
                {"state": "Coffee tomorrow?", "questions": questions},
            ]
        ),
        encoding="utf-8",
    )
    args = argparse.Namespace(
        requests=requests,
        samples=20,
        warmup=1,
        atol=1e-6,
        model=qwen3_package,
        max_num_batched_tokens=None,
        device="cpu",
        output=tmp_path / "timing.json",
    )
    perf.record(args)
    run = json.loads(args.output.read_bytes())
    assert len(run["group_ms"]) == 20 and len(run["answers"]) == 2
    assert run["identity"]["width"] == 2 and run["peak_bytes"] is None
    assert all(len(group) == 2 for group in run["request_phases_ms"])

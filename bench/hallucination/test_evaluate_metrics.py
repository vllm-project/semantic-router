import json
from unittest.mock import MagicMock

from bench.hallucination import evaluate
from bench.hallucination.datasets import HallucinationSample
from bench.hallucination.evaluate import DetectionResult, HallucinationBenchmark

STORED_ANSWER = "First for Women was started first."
GENERATED_ANSWER = "Arthur's Magazine was started first, in 1844."
FALSE_POSITIVES = 3


def labelled_sample():
    # HaluEval qa_samples row 0: the stored answer is labelled hallucinated.
    return HallucinationSample(
        id="halueval_0",
        context="Arthur's Magazine (1844-1846) was an American literary periodical.",
        question="Which magazine was started first Arthur's Magazine or First for Women?",
        gold_answer="",
        llm_response=STORED_ANSWER,
        is_faithful=False,
        metadata={"dataset": "halueval"},
    )


def router_reply(warnings):
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {
        "choices": [{"message": {"content": GENERATED_ANSWER}}]
    }
    response.headers = {
        "x-vsr-warnings": warnings,
        "x-vsr-trace": 'signals=("fact_check:needs_fact_check")',
    }
    return response


def test_router_verdict_is_not_scored_against_the_stored_answer_label(monkeypatch):
    sent = []

    def post(url, json, **kwargs):
        sent.append(json)
        return router_reply("hallucination")

    monkeypatch.setattr(evaluate.requests, "post", post)

    results = HallucinationBenchmark().run_benchmark(
        [labelled_sample()], model="m", verbose=False
    )

    # The router judged the generated answer; the stored answer never left.
    assert STORED_ANSWER not in json.dumps(sent)
    assert results.total_hallucinations_detected == 1
    # So the stored answer's label must not turn that verdict into a TP.
    assert results.results[0]["gt_is_faithful"] is None
    assert (
        results.true_positives
        + results.false_positives
        + results.true_negatives
        + results.false_negatives
        == 0
    )


def detection(sample_id, faithful, detected):
    return DetectionResult(
        sample_id=sample_id,
        question=f"question {sample_id}",
        context_length=10,
        response_length=10,
        model_used="m",
        hallucination_detected=detected,
        fact_check_needed=True,
        gt_is_faithful=faithful,
        latency_ms=1.0,
    )


def test_false_positive_examples_print_once(capsys):
    benchmark = HallucinationBenchmark()
    benchmark.results = [
        detection(f"fp{i}", faithful=True, detected=True)
        for i in range(FALSE_POSITIVES)
    ] + [detection("tn", faithful=True, detected=False)]

    results = benchmark.calculate_metrics("custom", "m")

    out = capsys.readouterr().out
    assert results.false_positives == FALSE_POSITIVES
    assert out.count("False Positive Examples:") == 1
    for i in range(FALSE_POSITIVES):
        assert out.count(f"Sample ID: fp{i}") == 1


def test_saved_json_has_null_accuracy_metrics_without_ground_truth(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        evaluate.requests, "post", lambda url, json, **kw: router_reply("hallucination")
    )
    results = HallucinationBenchmark().run_benchmark(
        [labelled_sample()], model="m", verbose=False
    )

    path = tmp_path / "results.json"
    evaluate.save_results_summary(results, path)
    saved = json.loads(path.read_text())

    # No row has a ground-truth label on the router path, so nothing was
    # measured: the summary must say null, not a 0.0 that reads as a score.
    for key in ("precision", "recall", "f1_score", "accuracy"):
        assert saved[key] is None, key
    assert saved["total_hallucinations_detected"] == 1

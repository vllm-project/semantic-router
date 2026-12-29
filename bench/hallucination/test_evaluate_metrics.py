import json
from unittest.mock import MagicMock

from bench.hallucination import evaluate
from bench.hallucination.datasets import HallucinationSample
from bench.hallucination.evaluate import HallucinationBenchmark

STORED_ANSWER = "First for Women was started first."
GENERATED_ANSWER = "Arthur's Magazine was started first, in 1844."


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
    # So the stored answer's label must not be attached to that verdict.
    assert "gt_is_faithful" not in results.results[0]


def test_saved_json_has_no_accuracy_metrics_on_the_router_path(monkeypatch, tmp_path):
    monkeypatch.setattr(
        evaluate.requests, "post", lambda url, json, **kw: router_reply("hallucination")
    )
    results = HallucinationBenchmark().run_benchmark(
        [labelled_sample()], model="m", verbose=False
    )

    path = tmp_path / "results.json"
    evaluate.save_results_summary(results, path)
    saved = json.loads(path.read_text())

    # The router path measures no accuracy, so the summary must not carry a
    # precision/recall/F1/accuracy or confusion count that reads as a score.
    for key in (
        "precision",
        "recall",
        "f1_score",
        "accuracy",
        "true_positives",
        "false_positives",
        "true_negatives",
        "false_negatives",
    ):
        assert key not in saved, key
    assert "gt_is_faithful" not in saved["results"][0]
    assert saved["total_hallucinations_detected"] == 1

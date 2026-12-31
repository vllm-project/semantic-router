"""The text group's startup check and the runtime's verification boundary."""

from copy import deepcopy

import pytest
from vllm_srun.errors import VerificationError
from vllm_srun.families.mobius import tp_steps, tp_weights
from vllm_srun.families.mobius.answers import answer
from vllm_srun.families.mobius.family import MobiusFamily
from vllm_srun.parallel.verification import verify_text
from vllm_srun.plugins.base import PackageRef, SurfaceRequest
from vllm_srun.supervision.readiness import GoldenResult
from vllm_srun.testing.mobius import write_extensions, write_fixture

from .test_runtime_group_binding import PAIR, Replica, group_runtime

ARCH = "AscendTest"
KEY = f"npu:{ARCH}"


@pytest.fixture(scope="module")
def text_model(tmp_path_factory):
    root = write_fixture(tmp_path_factory.mktemp("verification"))
    write_extensions(root, kinds=("extract", "span", "verify", "relation"))
    family = MobiusFamily()
    package = family.verify(PackageRef(root))
    frontend = tp_steps.frontend(package, tp_weights.describe(package), 2048)
    return family, package, frontend


@pytest.fixture
def golden(text_model, monkeypatch):
    family, package, frontend = text_model
    (request,) = family.golden(package)
    monkeypatch.setattr(family, "golden", lambda _: [request])
    plan = frontend.plan_surface(
        "decisions", SurfaceRequest("decisions", request["body"], None, False, 0.0)
    )
    probabilities = {
        "domain": [0.8, 0.1, 0.1],
        "reasoning": [0.7, 0.3],
        "difficulty": [0.2, 0.7, 0.1],
    }
    reply = frontend.finish_surface(
        plan, [probabilities[i.question_id] for i in plan.items]
    )
    return request, reply


def check_pair(model, request, first, second):
    replies = [first, second]

    def run(surface, body):
        assert surface == request["surface"] and body == request["body"]
        return replies.pop(0)

    result = verify_text(*model, run, accelerator="npu", arch=ARCH)
    assert not replies
    return result


def test_no_applicable_reference_stays_unverified(text_model, golden):
    request, reply = golden
    request["expected"] = dict.fromkeys(
        ("rocm:gfx942", "npu:other", f"{KEY}@float32"), reply["answers"]
    )
    result = check_pair(text_model, request, reply, deepcopy(reply))
    assert result.status == "unverified" and result.reference is None
    assert result.checked == result.matched == 0
    assert "2 NPU self-checks" in result.detail


def test_cuda_checks_both_runs_without_borrowing_another_reference(text_model, golden):
    request, reply = golden
    request["expected"] = {KEY: reply["answers"], "rocm:gfx942": reply["answers"]}

    def verify(first, second):
        runs = iter([first, second])
        return verify_text(*text_model, lambda *_: next(runs), accelerator="cuda")

    result = verify(reply, deepcopy(reply))
    assert result.status == "unverified" and result.reference is None
    assert result.checked == result.matched == 0
    assert "2 CUDA self-checks" in result.detail
    assert verify({}, {}).status == "failed"
    changed = deepcopy(reply)
    changed["answers"]["reasoning"]["noul"] += 0.001
    assert verify(reply, changed).status == "failed"

    request["expected"]["cuda"] = reply["answers"]
    assert verify(reply, reply) == GoldenResult("matched", 3, 3, "cuda")
    wrong = deepcopy(reply)
    wrong["answers"]["reasoning"]["noul"] += 0.1
    assert verify(wrong, wrong).status == "failed"
    request["expected"]["cuda"] = {}
    assert verify(reply, reply).status == "failed"


def test_prefer_hardware_record_and_check_both_runs(text_model, golden):
    request, reply = golden
    answers = reply["answers"]
    request["expected"] = {KEY: deepcopy(answers), "npu": answers}
    matched = check_pair(text_model, request, reply, reply)
    assert matched == GoldenResult("matched", 6, 6, KEY)

    # Both responses pass against the generic reference. Only the second
    # fails against the preferred hardware record, despite low drift.
    request["expected"][KEY]["reasoning"]["noul"] = 0.281
    other = deepcopy(reply)
    other["answers"]["reasoning"]["noul"] = 0.31
    failed = check_pair(text_model, request, reply, other)
    assert failed.status == "failed" and failed.reference == KEY
    assert (failed.checked, failed.matched) == (6, 5)
    del request["expected"][KEY]
    assert check_pair(text_model, request, reply, other).reference == "npu"


@pytest.mark.parametrize(
    "change", ["missing", "wrong-type", "wrong-options", "empty", "nan"]
)
def test_no_reference_still_rejects_stably_malformed_answers(
    text_model, golden, change
):
    request, reply = golden
    answers = reply["answers"]
    if change == "missing":
        del answers["reasoning"]
    elif change == "wrong-type":
        answers["reasoning"] = deepcopy(answers["domain"])
    elif change == "wrong-options":
        answers["domain"]["probabilities"] = {"other": 1.0}
    elif change == "empty":
        answers.clear()
    else:
        answers["reasoning"]["noul"] = float("nan")
    assert check_pair(text_model, request, reply, reply).status == "failed"


@pytest.mark.parametrize(
    ("name", "field", "value"),
    [
        ("domain", "choice", "math"),
        ("domain", "confidence", 1.1),
        ("difficulty", "confidence", -0.1),
        ("difficulty", "score", -0.1),
        ("difficulty", "score", 2.1),
    ],
)
def test_invalid_choice_or_range_fails_without_a_record(
    text_model, golden, name, field, value
):
    request, reply = golden
    reply["answers"][name][field] = value
    assert check_pair(text_model, request, reply, reply).status == "failed"


def test_rounding_at_score_limit_and_choice_ties(text_model, golden):
    request, reply = golden
    score = reply["answers"]["difficulty"]
    score["probabilities"] = {"0": 0.0, "1": 0.0, "2": 1.0000001}
    score["score"] = 2.0000002
    score["confidence"] = 1.0000001
    domain = reply["answers"]["domain"]
    domain["probabilities"] = {"math": 0.5, "code": 0.5, "other": 0.0}
    domain["choice"] = "code"
    assert check_pair(text_model, request, reply, reply).status == "unverified"
    domain["choice"] = "math"
    assert check_pair(text_model, request, reply, reply).status == "failed"


def test_close_probabilities_must_not_flip_a_recorded_choice(text_model, golden):
    request, reply = golden
    domain = reply["answers"]["domain"]
    domain.update(
        choice="math", probabilities={"code": 0.499, "math": 0.501, "other": 0.0}
    )
    expected = deepcopy(reply["answers"])
    expected["domain"].update(
        choice="code", probabilities={"code": 0.501, "math": 0.499, "other": 0.0}
    )
    request["expected"] = {KEY: expected}
    result = check_pair(text_model, request, reply, reply)
    assert result.status == "failed" and result.reference == KEY
    assert (result.checked, result.matched) == (3, 2)


@pytest.mark.parametrize(
    ("baseline", "candidate", "matches"),
    [
        # A long prefix: all three probabilities move by less than 0.02,
        # but both the weighted score and its confidence cross tolerance.
        ([0.705149, 0.097743, 0.197108], [0.722855, 0.096027, 0.181118], False),
        ([0.2, 0.7, 0.1], [0.185, 0.7, 0.115], False),  # score alone
        ([0.2, 0.7, 0.1], [0.209, 0.682, 0.109], False),  # confidence alone
        ([0.2, 0.7, 0.1], [0.201, 0.698, 0.101], True),
    ],
)
def test_record_checks_derived_values(text_model, golden, baseline, candidate, matches):
    request, reply = golden
    legend = list(reply["answers"]["difficulty"]["legend"].values())
    expected = deepcopy(reply["answers"])
    expected["difficulty"] = answer("score", [], legend, baseline)
    request["expected"] = {KEY: expected}
    reply["answers"]["difficulty"] = answer("score", [], legend, candidate)
    result = check_pair(text_model, request, reply, reply)
    if matches:
        assert result == GoldenResult("matched", 6, 6, KEY)
    else:
        assert result.status == "failed" and result.reference == KEY
        assert (result.checked, result.matched) == (3, 2)


def test_unrecorded_npu_still_checks_drift(text_model, golden):
    request, reply = golden
    other = deepcopy(reply)
    other["answers"]["reasoning"]["noul"] = 0.4
    result = check_pair(text_model, request, reply, other)
    assert result.status == "failed" and "deterministic" in result.detail


def test_explicitly_broken_record_is_not_an_unverified_load(text_model, golden):
    request, reply = golden
    request["expected"] = {KEY: {}, "npu": reply["answers"]}
    result = verify_text(*text_model, lambda *_: reply, accelerator="npu", arch=ARCH)
    assert result.status == "failed" and result.reference == KEY


@pytest.mark.parametrize(
    ("run", "result"),
    [
        (False, GoldenResult("matched", 2, 2, "pair-fixture")),
        (True, None),
        (True, GoldenResult()),
        (True, GoldenResult("matched", 0, 0, "pair-fixture")),
        (True, GoldenResult("matched", 2, 1, "pair-fixture")),
        (True, GoldenResult("matched", 2, 2)),
        (True, GoldenResult("failed", 2, 1, "pair-fixture", "wrong answer")),
    ],
)
def test_bad_group_verification_never_enables_traffic(run, result):
    owner = Replica()

    def verify(reference):
        if run:
            reference("classify", PAIR)
        return result

    runtime = group_runtime(lambda: owner, verify=verify)
    try:
        with pytest.raises(VerificationError):
            runtime.load()
        health = runtime.lookup(None).health
        assert health.golden.status == "failed"
        assert not health.ready and "traffic" not in owner.events
        if result and result.status == "failed":
            assert health.golden == result
    finally:
        assert not runtime.stop()


def test_self_check_allows_traffic_without_claiming_a_match():
    owner = Replica()
    result = GoldenResult("unverified", detail="two stable responses")

    def verify(reference):
        assert reference("classify", PAIR) == reference("classify", PAIR)
        return result

    runtime = group_runtime(lambda: owner, verify=verify)
    try:
        runtime.load()
        served = runtime.lookup(None)
        assert served.health.ready
        assert served.card([])["golden"] == result.describe()
        assert owner.events == ["start", "reference", "reference", "traffic"]
    finally:
        assert not runtime.stop()

"""Client-controlled stream recovery uses observable events, never prompt text."""

import pytest

from recipe_lab.run.turn_control import Feedback, run_turns


def run(*responses, **options):
    seen = []
    results = iter(responses)

    def execute(turn):
        seen.append(turn)
        return next(results)

    status = run_turns(execute, **{"steps": 10, "seconds": 60, **options})
    return status, seen


@pytest.mark.parametrize(
    ("event", "action"),
    [
        ("repeated_text", "replan"),
        ("truncated_tool_arguments", "split_tool"),
        ("reasoning_without_answer", "answer_now"),
    ],
)
def test_fresh_recovery_then_ordinary_work(event, action):
    status, seen = run(
        Feedback(event, True), Feedback("continue"), Feedback("submitted")
    )
    assert status == "submitted"
    assert [(t.action, t.request_class) for t in seen] == [
        ("work", None),
        (action, "recovery"),
        ("work", None),
    ]


@pytest.mark.parametrize(
    "feedback",
    [
        Feedback("repeated_text"),
        Feedback("truncated_tool_arguments", False),
        Feedback("reasoning_without_answer", 1),
        Feedback("length", True),
        Feedback("cancelled", True),
        Feedback("timeout", True),
        Feedback("disconnect", True),
    ],
)
def test_no_implicit_or_unsafe_retry(feedback):
    status, seen = run(feedback)
    assert status == feedback.event
    assert len(seen) == 1


def test_one_budget_per_task_including_failures():
    loop = Feedback("repeated_text", True)
    before_stop = run(loop, Feedback("continue"), loop)[1]
    assert [t.action for t in before_stop] == ["work", "replan", "work"]
    assert len(run(loop, recovery_limit=0)[1]) == 1
    assert run(loop, steps=1)[0] == "step_limit"
    status, seen = run(loop, clock=iter([0, 1, 60]).__next__)
    assert status == "deadline"
    assert [t.timeout_seconds for t in seen] == [59]


@pytest.mark.parametrize(
    "options",
    [{"steps": True}, {"seconds": float("inf")}, {"recovery_limit": -1}],
)
def test_invalid_budgets(options):
    with pytest.raises(ValueError):
        run(**options)

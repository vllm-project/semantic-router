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


def test_check_and_confirm_only_the_last_verified_version():
    status, seen = run(
        Feedback("continue", verified_checkpoint="first"),
        Feedback("continue", verified_checkpoint="second"),
        Feedback("continue"),
        Feedback("ready", verified_checkpoint="second"),
        Feedback("submitted"),
        steps=5,
        reserve_steps=2,
    )
    assert status == "submitted"
    assert [(t.action, t.request_class, t.checkpoint) for t in seen[-2:]] == [
        ("verify", "finalization", "second"),
        ("finalize", "finalization", "second"),
    ]


def test_deadline_stops_exploration_before_step_limit():
    status, seen = run(
        Feedback("repeated_text", True),
        Feedback("ready", verified_checkpoint="checked"),
        Feedback("continue"),
        clock=iter([10, 12, 60, 60, 64]).__next__,
        reserve_steps=2,
        reserve_seconds=10,
    )
    assert status == "unconfirmed"
    assert [(t.action, t.timeout_seconds) for t in seen] == [
        ("work", 48),
        ("verify", 5),
        ("finalize", 6),
    ]


def test_reserve_is_never_spent_on_recovery_or_automatic_delivery():
    status, seen = run(
        Feedback("truncated_tool_arguments", True),
        Feedback("continue"),
        steps=3,
        reserve_steps=2,
    )
    assert status == "unverified"
    assert [t.action for t in seen] == ["work", "verify"]
    assert run(Feedback("ready"), steps=2, reserve_steps=2)[0] == "unverified"
    assert run(Feedback("cancelled"), steps=2, reserve_steps=2)[0] == "cancelled"
    assert (
        run(
            Feedback("ready", verified_checkpoint="check"),
            steps=2,
            reserve_steps=2,
            clock=iter([0, 0, 1, 60]).__next__,
        )[0]
        == "deadline"
    )


def test_unsafe_failure_and_invalid_checkpoint_cannot_trigger_handoff():
    failure = Feedback("truncated_tool_arguments")
    assert run(failure, steps=3, reserve_steps=2)[0] == failure.event
    for event, key in [("continue", " "), ("timeout", "partial"), ("ready", True)]:
        with pytest.raises(ValueError):
            Feedback(event, verified_checkpoint=key)


@pytest.mark.parametrize(
    "options",
    [
        {"reserve_steps": 1},
        {"reserve_steps": 11},
        {"reserve_steps": True},
        {"reserve_seconds": 10},
        {"reserve_steps": 2, "reserve_seconds": 70},
        {"reserve_steps": 2, "reserve_seconds": float("nan")},
    ],
)
def test_reserve_must_fit_the_task(options):
    with pytest.raises(ValueError):
        run(**options)

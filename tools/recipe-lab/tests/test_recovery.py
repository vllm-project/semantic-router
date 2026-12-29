"""Offline fault injection through the normal staged schedule commands."""

from contextlib import nullcontext
from pathlib import Path

import pytest
from recipe_lab.core.loop_evidence import digest
from recipe_lab.evidence import batch, recovery, schedule
from tests import test_staged_search_cli as staged
from tests.test_loop import get, put

trial = staged.trial


def prepare(pilot, mode, extra, width=1, **options):
    cli = pilot.run.cli
    staged.install_recipe(pilot)
    evidence = staged.observed_prefixes(pilot, "fixed")
    if width > 1:
        staged.set_parallelism(pilot.root, width)
    pilot.base = pilot.run.record("fixed")
    protocol, common, enrollment = staged.enroll(
        pilot,
        episodes=4,
        **({"max_concurrency": width} if width > 1 else {}),
        **({"recovery": {"mode": mode, "extra_episodes": extra}} if mode else {}),
        **options,
        parent_selection="portfolio",
        ranking={"priorities": ["resolved", "seconds"]},
        promotion={"guards": [{"metric": "resolved"}]},
    )
    current = cli(
        "search-stage",
        "--study",
        staged.STUDY,
        "--parent",
        pilot.base,
        "--fast",
        "B",
        "--signal-evidence",
        evidence,
    )
    card, _, _ = staged.build_card(pilot.root, pilot, current, evidence, "stage-one")
    pilot.active_card = card
    pilot.search = (protocol, common, enrollment)
    return lambda *opts: cli("schedule", "--card", card, *opts)


def claim(poll, slot, session="a"):
    return poll("--claim", slot["assignment_id"], "--session-id", session * 64)


def outage(pilot, slot, session="a"):
    proof = pilot.root / "stop.log"
    proof.write_bytes(b"external interruption")
    path = pilot.root / (slot["assignment_id"] + ".json")
    controls = pilot.ledger.measure(pilot.base)["cases"][slot["task"]]["controls"]
    put(
        path,
        {
            "schema": "recipe-lab-interruption-v1",
            "split": "dev",
            "task": slot["task"],
            "assignment_id": slot["assignment_id"],
            "config_sha256": slot["config_sha256"],
            "controls_sha256": digest(schedule.canonical(controls).encode()),
            "session_id": session * 64,
            "execution_id": digest(slot["assignment_id"].encode()),
            "reason": "external_stop",
            "started_ns": 10,
            "ended_ns": 2000000010,
            "evidence": {"file": proof.name, "sha256": digest(proof.read_bytes())},
        },
    )
    return {**slot, "interruption": str(path)}


def submit(pilot, poll, slot, *, failed=False, session="a"):
    claim(poll, slot, session)
    result = (
        outage(pilot, slot, session)
        if failed
        else pilot.fresh_run(slot, strict=True, seconds=8, fresh_replay_ids=True)
    )
    put(pilot.attempt, result)
    return poll("--attempt", pilot.attempt)


def test_reconcile_ledger_after_crash_before_inbox_publication(trial):
    poll = prepare(trial, "resume", 0)
    slot = poll()["next"]
    claim(poll, slot)
    # The grade reached the ledger, but the coordinator never got its record ID.
    result = trial.fresh_run(slot, strict=False, seconds=8, fresh_replay_ids=True)
    put(trial.attempt, outage(trial, slot))
    with pytest.raises(SystemExit):
        poll("--attempt", trial.attempt)
    step = poll("--reconcile")
    assert step["checkpoint"]["ingested"] == [slot["assignment_id"]]
    assert step["recovery"]["physical_episodes"] == 1
    assert step["recovery"]["interrupted_episodes"] == 0
    assert (
        get(Path(step["state"]))["attempts"][0]["evidence"]["measurement"]
        == result["measurement"]
    )
    assert step == poll("--reconcile")


def test_recover_completed_before_submission_and_refuse_unknown_start(trial):
    poll = prepare(trial, "resume", 0)
    plan = poll()
    slot = plan["next"]
    key = slot["assignment_id"]

    def lose_writer(*args):
        raise RuntimeError("offline crash")

    with pytest.raises(RuntimeError, match="offline crash"):
        batch.run_batch(
            plan,
            prepare=lambda *args: nullcontext(),
            claim=lambda _, s: claim(poll, s),
            execute=lambda _, s: trial.fresh_run(
                s, strict=True, seconds=8, fresh_replay_ids=True
            ),
            submit=lose_writer,
        )
    assert poll()["checkpoint"]["completed"] == [key]
    step = poll("--reconcile")
    assert step["spent_episodes"] == 1 and step == poll("--reconcile")
    assert step["next"]["task"] != slot["task"]
    with pytest.raises(SystemExit):
        claim(poll, step["next"], "b")
    pending = claim(poll, step["next"])
    assert pending["checkpoint"]["unresolved"] == [step["next"]["assignment_id"]]
    assert not pending["checkpoint"]["assigned"]
    with pytest.raises(SystemExit):
        claim(poll, step["next"])
    assert poll("--reconcile") == pending
    assert trial.run.cli("search-stage", "--study", staged.STUDY)["trial_episodes"] == 2


@pytest.mark.parametrize(
    "mode,extra,count", [("resume", 1, 3), ("segmented", 1, 3), ("restart_trial", 2, 4)]
)
def test_verified_outage_and_budgeted_recovery(trial, mode, extra, count):
    poll = prepare(trial, mode, extra)
    plan = poll()
    first = submit(trial, poll, plan["next"])
    old = first["next"]
    step = submit(trial, poll, old, failed=True)
    assert step["status"] == "run"
    assert step["next"]["assignment_id"] != old["assignment_id"]
    assert step["recovery"]["physical_episodes"] == 2
    assert step == poll("--reconcile") == poll("--attempt", trial.attempt)
    assert step["recovery"]["interrupted_episodes"] == 1
    session = "a" if mode == "resume" else "b"
    if mode == "restart_trial":
        assert step["next"]["task"] == plan["next"]["task"]
        assert step["checkpoint"]["generation"] != plan["checkpoint"]["generation"]
        with pytest.raises(SystemExit):
            claim(poll, step["next"])
        step = submit(trial, poll, step["next"], session=session)
    assert step["next"]["task"] == old["task"]
    done = submit(trial, poll, step["next"], session=session)
    assert done["status"] == "advance" and done["spent_episodes"] == count
    assert done["recovery"]["search_episodes"] == 2
    assert done["recovery"]["recovery_episodes"] == extra
    assert done["recovery"]["valid_episodes"] == 2
    assert done == poll("--attempt", trial.attempt) == poll("--reconcile")
    summary = trial.run.cli("decision-summary", "--card", trial.active_card)
    assert summary["recovery"] == done["recovery"]
    assert summary["cost"]["spent_episodes"] == count
    assert summary["cost"]["invalid_attempts"] == 1
    assert summary["cost"]["invalid_attempt_wall_seconds"] == 2
    report = trial.run.cli("search-stage", "--study", staged.STUDY)
    assert (
        report["remaining_episodes"] == 2 and report["remaining_recovery_episodes"] == 0
    )
    assert report["trial_episodes"] == count
    if mode == "segmented":
        assert done["recovery"]["segmented"] and done["objective_reward"] == 0
        assert report["best"]["rank"] is None
    else:
        assert report["best"]["rank"] is not None
    protocol, common, enrollment = trial.search
    frozen = staged.freeze(
        trial.root,
        trial.run.cli,
        enrollment,
        protocol,
        common,
        report["best"]["config_sha256"],
        [trial.active_card],
    )
    assert frozen["methods"][staged.METHOD]["dev_episodes"] == count
    assert frozen["methods"][staged.METHOD]["recovery_episodes"] == extra
    excluded = get(Path(frozen["freeze"]))["development_exclusions"]
    assert len(excluded["episodes"]) == extra
    if mode == "restart_trial":
        assert excluded["request_sha256"]
    (trial.root / "stop.log").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        poll()


@pytest.mark.parametrize("mode", ["restart_trial", "segmented"])
def test_parallel_drain_and_late_completion(trial, mode):
    poll = prepare(trial, mode, 2, width=2)
    plan = poll()
    first, last = plan["assignments"]
    claim(poll, first)
    claim(poll, last)
    put(trial.attempt, outage(trial, first))
    step = poll("--attempt", trial.attempt)
    assert step["status"] == "run" and step["checkpoint"]["unresolved"] == [
        last["assignment_id"]
    ]
    assert step["recovery"]["restarts"] == 0
    if mode == "restart_trial":
        assert not step["checkpoint"]["assigned"]
    else:
        with pytest.raises(SystemExit):
            claim(poll, step["assignments"][-1], "b")
    result = trial.fresh_run(last, strict=True, seconds=8, fresh_replay_ids=True)
    inbox = step["checkpoint"]["inbox"]
    batch.save_completion(inbox, last, result)
    batch.save_completion(inbox, last, result)
    with pytest.raises(ValueError, match="conflicting"):
        batch.save_completion(inbox, last, dict(result, measurement="other"))
    step = poll("--reconcile")
    assert step == poll("--reconcile")
    assert step["recovery"]["physical_episodes"] == 2
    to_run = step["assignments"]
    assert len(to_run) == (2 if mode == "restart_trial" else 1)
    assert {s["assignment_id"] for s in to_run}.isdisjoint(
        {s["assignment_id"] for s in plan["assignments"]}
    )
    for slot in to_run:
        step = submit(trial, poll, slot, session="b")
    assert step["status"] == "advance"
    assert step["recovery"]["physical_episodes"] == 2 + len(to_run)
    assert step["recovery"]["valid_episodes"] == 2


def test_cannot_replace_task_failure_or_overdraw_reserve(trial):
    poll = prepare(trial, "restart_trial", 0)
    first = submit(trial, poll, poll()["next"])
    slot = first["next"]
    claim(poll, slot)
    row = outage(trial, slot)
    put(trial.attempt, row)
    path = Path(row["interruption"])
    evidence = get(path)
    for field, bad in (
        ("reason", "time_limit"),
        ("controls_sha256", "2" * 64),
        ("session_id", "0" * 64),
    ):
        put(path, {**evidence, field: bad})
        with pytest.raises(SystemExit):
            poll("--attempt", trial.attempt)
    put(path, evidence)
    stop = poll("--attempt", trial.attempt)
    assert stop["status"] == "defer" and stop["spent_episodes"] == 2
    assert stop["recovery"]["restarts"] == 0
    assert (
        trial.run.cli("decision-summary", "--card", trial.active_card)["decision"]
        == "defer"
    )


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"mode": "invalid"},
        {"mode": "resume", "extra_episodes": True},
        {"mode": "resume", "extra_episodes": -1},
    ],
)
def test_reject_ambiguous_recovery(spec):
    with pytest.raises(ValueError):
        recovery.resolve(spec)


@pytest.mark.parametrize("failure_first", [False, True])
def test_outage_never_clears_a_protected_loss(trial, failure_first):
    poll = prepare(
        trial, "restart_trial", 2, width=2, protected_tasks=["guard", "task"]
    )
    a, b = poll()["assignments"]
    claim(poll, a)
    claim(poll, b)
    receipts = [
        outage(trial, a),
        trial.fresh_run(b, strict=False, fresh_replay_ids=True),
    ]
    for row in reversed(receipts) if failure_first else receipts:
        put(trial.attempt, row)
        step = poll("--attempt", trial.attempt)
    assert step["status"] == "drop" and step["regressed_task"] == b["task"]
    assert step["recovery"]["restarts"] == 0
    protocol, common, enrollment = trial.search
    parent = trial.ledger.measure(trial.base)["config_sha256"]
    result = staged.freeze(
        trial.root,
        trial.run.cli,
        enrollment,
        protocol,
        common,
        parent,
        [trial.active_card],
    )
    assert result["methods"][staged.METHOD]["policy_sha256"] == parent


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("mode", [None, "resume"])
def test_conflicting_grades_block_direct_recovery_and_freeze(trial, late, capsys, mode):
    import shutil

    poll = prepare(trial, mode, 0)
    slot = poll()["next"]
    if mode:
        claim(poll, slot)
    good = trial.fresh_run(slot, strict=True, fresh_replay_ids=True)
    put(trial.attempt, good)
    if late:
        step = poll("--attempt", trial.attempt)
        assert step == poll("--attempt", trial.attempt)
        original = trial.root / slot["assignment_id"]
        copied = trial.run.cli(
            "record",
            "--run",
            original,
            "--arm",
            "draft",
            "--config",
            original / "config.yaml",
            "--public-model",
            "public",
            "--strong",
            "A",
            "--hypothesis",
            "second ledger import",
        )
        put(trial.attempt, {**good, "measurement": copied["record_id"]})
        assert step == poll("--attempt", trial.attempt)
        if mode:
            claim(poll, step["next"])
        put(
            trial.attempt,
            trial.fresh_run(
                step["next"], strict=True, seconds=8, fresh_replay_ids=True
            ),
        )
        assert poll("--attempt", trial.attempt)["status"] == "advance"
    second = trial.root / "duplicate"
    shutil.copytree(trial.root / slot["assignment_id"], second)
    folder = second / "dsh/runs" / slot["task"] / "draft/main"
    bad = {"correct": False, "criteria": {"delivered": {"passed": False}}}
    put(folder / "grade/score.json", bad)
    put(
        folder / "result.json",
        dict(get(folder / "result.json"), grade=bad, execution_id="other"),
    )
    trial.run.cli(
        "record",
        "--run",
        second,
        "--arm",
        "draft",
        "--config",
        second / "config.yaml",
        "--public-model",
        "public",
        "--strong",
        "A",
        "--hypothesis",
        "other outcome",
    )
    commands = [("--attempt", trial.attempt)]
    if mode:
        commands.append(("--reconcile",))
    for command in commands:
        with pytest.raises(SystemExit):
            poll(*command)
        elapsed = trial.ledger.measure(good["measurement"])["cases"][slot["task"]][
            "seconds"
        ]
        message = capsys.readouterr().err
        assert "2 physical episodes" in message
        assert f"{2 * elapsed:g} recorded seconds" in message
    if late:
        protocol, common, enrollment = trial.search
        with pytest.raises(SystemExit):
            staged.freeze(
                trial.root,
                trial.run.cli,
                enrollment,
                protocol,
                common,
                slot["config_sha256"],
                [trial.active_card],
            )
        assert "multiple grades" in capsys.readouterr().err

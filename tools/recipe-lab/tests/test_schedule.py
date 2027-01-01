"""Freeze a development card over real CLI test packets and resume its comparisons."""

import json
import shutil
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_loop as fixtures
import test_signature
import test_window_action
from recipe_lab.core.loop_evidence import digest
from recipe_lab.evidence.schedule import (
    assigned_plan,
    canonical,
    checked_protocol,
    decision,
    gateway_evidence,
    schedule,
)
from recipe_lab.evidence.signature import signature
from recipe_lab.loop import Ledger
from recipe_lab.search.search_accounting import protected_losses
from recipe_lab.search.stages import check_signature_scope


def test_parallel_drain_and_budget():
    tasks = ["guard", "target", "third", "fourth", "last"]
    card = {
        "guard_task": tasks[0],
        "target_task": tasks[1],
        "decisions": {"drop": "discard"},
        "budget_episodes": 5,
        "repeats": 1,
        "_cohort": {
            "max_concurrency": 3,
            "tasks": tasks,
            "protected": ["target"],
            "strict_parents": [],
            "reference": [
                {"task": t, "repeat": 1, "seconds": 4, "strict": True} for t in tasks
            ],
        },
    }
    report = {
        "base_config_sha256": "a" * 64,
        "candidate_sha256": "b" * 64,
        "by_task": {t: {"changed": 1} for t in tasks},
    }

    def plan(*history):
        return assigned_plan(card, report, history, "e" * 64)

    def done(slot, **changes):
        return {**slot, "seconds": 2, "valid": True, "strict": True, **changes}

    a, b, c = plan()["assignments"]
    loss = done(b, strict=False)
    waiting = plan(loss)
    assert waiting["draining"] and waiting["assignments"] == [a, c]
    assert plan(loss, done(c, valid=False))["assignments"] == [a]
    final = plan(loss, done(c), done(a))
    assert final["status"] == "drop" and final["regressed_task"] == "target"
    assert final["spent_episodes"] == 3 and not final["reserved_episodes"]
    assert final["paired_by_task"]["third"]["joint_successes"] == 1
    # An unrelated strict failure can precede the protected loss while draining.
    card["_cohort"]["strict_parents"] = [report["base_config_sha256"]]
    for pair in ((a, b), (b, a)):
        drained = plan(*(done(slot, strict=False) for slot in pair), done(c))
        assert drained["regressed_task"] == "guard"
        assert not drained["paired_by_task"]["fourth"]["candidate_passes"]
        for tasks in (["target"], ["guard", "target"]):
            assert (
                protected_losses({"protected_tasks": tasks}, drained["paired_by_task"])
                == tasks
            )
    card["_cohort"]["strict_parents"] = []
    # A non-protected loss does not stop a batch objective.
    partial = plan(done(c, strict=False))
    assert not partial["draining"] and partial["assignments"][-1]["task"] == "fourth"
    card["budget_episodes"] = 2
    assert plan()["assignments"] == [a, b]
    assert plan(done(b, valid=False))["assignments"] == [a]
    assert plan(done(b, valid=False), done(a))["status"] == "defer"


class ScheduleTest(unittest.TestCase):
    def setUp(self):
        action = test_window_action.WindowTest()
        action.setUp()
        self.addCleanup(action.doCleanups)
        self.run = action.run_fixture
        self.root = action.root
        self.ledger = Ledger(self.run.workspace)
        self.card = self.root / "card.json"
        self.attempt = self.root / "attempt.json"
        self.space = self.root / "space.yaml"
        fixtures.put(self.space, action.space)
        for arm in ("fixed", "draft"):
            root = self.root / arm / "dsh"
            frozen = fixtures.get(root / "frozen.json")
            task_spec = frozen["cases"]["task"]
            frozen["cases"]["guard"] = dict(task_spec, instruction_sha256="f" * 64)
            fixtures.put(root / "frozen.json", frozen)
            shutil.copytree(root / "runs/task", root / "runs/guard")
            shutil.copytree(root / "bindings/task", root / "bindings/guard")
            for task in ("task", "guard"):
                folder = root / "runs" / task / arm / "main"
                cfg = fixtures.get(folder / "provider.json")
                cfg[1]["config"]["providers"]["source"]["api"] = "openai-completions"
                fixtures.put(folder / "provider.json", cfg)
                for file in ("protocol.json", "result.json"):
                    data = fixtures.get(folder / file)
                    data["prompt_sha256"] = frozen["cases"][task]["instruction_sha256"]
                    if file == "protocol.json":
                        data["verified_task_packet_sha256"] = digest(
                            (root / "frozen.json").read_bytes()
                        )
                    fixtures.put(folder / file, data)
                (folder / "requests.jsonl").write_bytes(
                    test_signature.encode_rows(test_signature.receipts([4]))
                )
        self.base = self.run.record("fixed")
        self.candidate = self.root / "draft/config.yaml"
        self.candidate.unlink()
        self.run.cli(
            "propose",
            "--base",
            self.base,
            "--space",
            self.space,
            "--upper",
            8,
            "--out",
            self.candidate,
        )
        for task in ("guard", "task"):
            binding = self.root / "draft/dsh/bindings" / task / "draft.json"
            fixtures.put(
                binding,
                dict(
                    fixtures.get(binding),
                    source_sha256=digest(self.candidate.read_bytes()),
                ),
            )
        self.measured = self.run.record("draft")
        self.report = signature(
            self.ledger,
            SimpleNamespace(
                base=self.base,
                prefixes=self.base,
                candidate=self.candidate,
                space=self.space,
                upper=8,
            ),
        )
        report = self.root / "signature.json"
        fixtures.put(report, self.report)
        action = self.report["action"]

        def gateway_row(count, before, after):
            return {
                "case": f"count-{count}",
                "roles": ["user"] + ["assistant", "tool"] * count,
                "request_sha256": digest(f"probe-{count}".encode()),
                "http": 200,
                "done": True,
                "selected": after,
                "returned": after,
                "decision": "late",
                "parent": {
                    "request_sha256": digest(f"probe-{count}".encode()),
                    "http": 200,
                    "done": True,
                    "selected": before,
                    "returned": before,
                    "decision": "late" if before == after else "fallback",
                },
            }

        gateway = {
            "kind": "real",
            "backend_mode": "real",
            "passed": True,
            "source_sha": self.report["candidate_sha256"],
            "parent_source_sha": self.report["base_config_sha256"],
            "projected_sha": self.report["candidate_sha256"],
            "public_model": "public",
            "probes": [
                gateway_row(action["before_upper"], "B", "B"),
                gateway_row(action["after_upper"], "A", "B"),
            ],
        }
        gateway_path = self.root / "gateway.json"
        fixtures.put(gateway_path, gateway)
        self.protocol = {
            "schema": "recipe-lab-schedule-v1",
            "study": "pilot",
            "based_on": self.base,
            "signature": report.name,
            "signature_sha256": digest(report.read_bytes()),
            "space": self.space.name,
            "candidate": "draft/config.yaml",
            "hypotheses": ["more handoffs help", "more handoffs add work"],
            "prediction": "guard stays solved and target finishes quicker",
            "target_task": "task",
            "guard_task": "guard",
            "decisions": {
                "advance": "confirm on more dev cases",
                "revise": "check elapsed spans",
                "drop": "keep baseline",
            },
            "budget_episodes": 4,
            "repeats": 1,
            "gateway_receipt": gateway_path.name,
            "gateway_receipt_sha256": digest(gateway_path.read_bytes()),
        }
        fixtures.put(self.card, self.protocol)

    def poll(self, attempt=None):
        if attempt is not None:
            fixtures.put(self.attempt, attempt)
        return schedule(
            self.ledger,
            SimpleNamespace(
                card=self.card, attempt=self.attempt if attempt is not None else None
            ),
        )

    def fresh_run(
        self,
        slot,
        *,
        status="completed",
        seconds=8,
        early=False,
        rewrap=False,
        receipts=None,
        fresh_replay_ids=False,
        strict=None,
        termination=None,
        single_task=True,
        launch_assignment=None,
        frozen_split=None,
    ):
        arm = "fixed" if slot["role"] == "baseline" else "draft"
        assignment = slot["assignment_id"]
        task = slot["task"]
        source = self.root / assignment
        shutil.copytree(self.root / arm, source)
        dsh = source / "dsh"
        folder = dsh / "runs" / task / arm / "main"
        frozen = fixtures.get(dsh / "frozen.json")
        if frozen_split is not None:
            frozen["split"] = frozen_split
        if single_task:
            frozen["cases"] = {task: frozen["cases"][task]}
            for other in ("task", "guard"):
                if other == task:
                    continue
                shutil.rmtree(dsh / "runs" / other, ignore_errors=True)
                (dsh / "bindings" / other / (arm + ".json")).unlink(missing_ok=True)
        fixtures.put(dsh / "frozen.json", frozen)
        if (single_task or frozen_split) and (folder / "protocol.json").is_file():
            protocol = fixtures.get(folder / "protocol.json")
            protocol["verified_task_packet_sha256"] = digest(
                (dsh / "frozen.json").read_bytes()
            )
            fixtures.put(folder / "protocol.json", protocol)
        binding = dsh / "bindings" / task / (arm + ".json")
        fixtures.put(binding, dict(fixtures.get(binding), assignment_id=assignment))
        if receipts is not None:
            (folder / "requests.jsonl").write_bytes(
                test_signature.encode_rows(receipts)
            )
        if fresh_replay_ids:
            native_log = source / task / "requests.jsonl"
            dsh_log = folder / "requests.jsonl"
            native_rows = [
                json.loads(line) for line in native_log.read_bytes().splitlines()
            ]
            dsh_rows = [json.loads(line) for line in dsh_log.read_bytes().splitlines()]
            replies = {r["replay_id"]: r for r in dsh_rows if r["event"] == "response"}
            for index, row in enumerate(native_rows):
                headers = row["response_headers"]
                reply = replies[headers["x-vsr-replay-id"]]
                rid = f"{assignment}-{index}"
                row["request_id"] = headers["x-vsr-replay-id"] = reply["replay_id"] = (
                    rid
                )
            native_log.write_bytes(test_signature.encode_rows(native_rows))
            dsh_log.write_bytes(test_signature.encode_rows(dsh_rows))
        result = folder / "result.json"
        native = fixtures.get(result)
        if strict is not None:
            grade = {"correct": strict, "criteria": {"delivered": {"passed": strict}}}
            fixtures.put(folder / "grade/score.json", grade)
            native["grade"] = grade
        if termination is not None:
            native["termination"] = termination
        if not rewrap:
            native["execution_id"] = assignment
        if status == "model_endpoint_error":
            native["termination"] = status
        if status == "grader_error":
            native["judge_exit"] = 2
        fixtures.put(result, native)
        controls = self.ledger.measure(self.base)["cases"][task]["controls"]
        common = {
            "assignment_id": launch_assignment or assignment,
            "clock": "CLOCK_BOOTTIME",
            "boot_id": "test-boot",
        }
        fixtures.put(
            folder / "execution-start.json",
            dict(
                common,
                monotonic_ns=5,
                controls_sha256=digest(canonical(controls).encode()),
            ),
        )
        fixtures.put(
            folder / "execution-end.json",
            dict(
                common,
                monotonic_ns=5 + seconds * 10**9,
                status=status,
                runner_exit=1 if status == "runner_error" else 0,
                judge_exit=2 if status == "grader_error" else None,
            ),
        )
        if status == "completed":
            measurement = self.run.cli(
                "record",
                "--run",
                source,
                "--arm",
                arm,
                "--config",
                source / "config.yaml",
                "--public-model",
                "public",
                "--strong",
                "A",
                "--hypothesis",
                "paired prospective case",
            )["record_id"]
            return dict(slot, measurement=measurement)
        if early:
            for name in (
                "protocol.json",
                "result.json",
                "requests.jsonl",
                "provider.json",
            ):
                (folder / name).unlink()
        return dict(slot, invalid_run=str(source), arm=arm)

    def test_paired_schedule_and_idempotent_reimport(self):
        step = self.poll()
        self.assertEqual(step, self.run.cli("schedule", "--card", self.card))
        for task, role in (
            ("guard", "baseline"),
            ("guard", "candidate"),
            ("task", "candidate"),
            ("task", "baseline"),
        ):
            self.assertEqual((step["next"]["task"], step["next"]["role"]), (task, role))
            attempt = self.fresh_run(step["next"])
            step = self.poll(attempt)
            self.assertEqual(step, self.poll(attempt))
        self.assertEqual(step["status"], "advance")
        self.assertEqual(step["spent_episodes"], 4)
        self.assertEqual(step["seconds_all_attempts"], 45)
        self.assertEqual(step["paired_by_task"]["guard"]["joint_seconds_saved"], 2.5)

    def test_invalid_attempt_counts_and_retry_gets_new_assignment(self):
        slot = self.poll()["next"]
        attempt = self.fresh_run(slot, status="model_endpoint_error")
        step = self.poll(attempt)
        self.assertEqual(
            (
                step["next"]["role"],
                step["invalid_attempts"],
                step["invalid_attempt_wall_seconds"],
            ),
            ("baseline", 1, 8),
        )
        self.assertNotEqual(slot["assignment_id"], step["next"]["assignment_id"])
        self.assertEqual(step, self.poll(attempt))
        step = self.poll(self.fresh_run(step["next"]))
        self.assertEqual(step["spent_episodes"], 2)
        self.assertEqual(step["next"]["role"], "candidate")
        step = self.poll(self.fresh_run(step["next"]))
        step = self.poll(self.fresh_run(step["next"]))
        self.assertEqual(step["status"], "defer")
        self.assertEqual(step["seconds_all_attempts"], 40.5)

    def test_opposite_quality_pairs_require_repeat_before_latency_promotion(self):
        card = dict(self.protocol, budget_episodes=8, repeats=2)
        fixtures.put(self.card, card)
        step = self.poll()
        for _ in range(8):
            slot = step["next"]
            expected = (slot["repeat"] == 1) == (slot["role"] == "baseline")
            strict = expected if slot["task"] == "guard" else True
            step = self.poll(self.fresh_run(slot, strict=strict))
        self.assertEqual(step["status"], "defer")
        self.assertGreater(step["paired_by_task"]["task"]["joint_seconds_saved"], 0)
        summary = self.run.cli("decision-summary", "--card", self.card)
        self.assertEqual(summary["repeat_tasks"], ["guard"])

    def test_runner_and_judge_failures_have_measured_cost_and_no_grade(self):
        slot = self.poll()["next"]
        attempt = self.fresh_run(slot, status="runner_error", early=True)
        step = self.poll(attempt)
        self.assertEqual(step["invalid_attempt_wall_seconds"], 8)
        next_attempt = self.fresh_run(step["next"], status="grader_error", seconds=4)
        folder = self.root / next_attempt["assignment_id"] / "dsh/runs/guard/fixed/main"
        end = folder / "execution-end.json"
        genuine = fixtures.get(end)
        fixtures.put(end, {**genuine, "boot_id": "after-reboot"})
        with self.assertRaisesRegex(ValueError, "same-boot"):
            self.poll(next_attempt)
        fixtures.put(end, {**genuine, "judge_exit": 0})
        with self.assertRaisesRegex(ValueError, "grader failure"):
            self.poll(next_attempt)
        fixtures.put(end, genuine)
        step = self.poll(next_attempt)
        self.assertEqual(step["seconds_all_attempts"], 12)
        self.assertEqual(step["invalid_attempts"], 2)
        self.assertEqual(step["paired_by_task"]["guard"]["joint_successes"], 0)

    def test_wrong_identity_or_changed_card_fails_closed(self):
        slot = self.poll()["next"]
        with self.assertRaisesRegex(ValueError, "scheduled development configuration"):
            self.poll(dict(slot, measurement=self.measured))
        self.assertEqual(self.poll()["spent_episodes"], 0)
        fixtures.put(self.card, dict(self.protocol, budget_episodes=10))
        with self.assertRaisesRegex(ValueError, "changed after enrollment"):
            self.poll()

    def test_historical_parent_and_rewrapped_execution_are_rejected(self):
        slot = self.poll()["next"]
        with self.assertRaisesRegex(ValueError, "matching prospective assignment"):
            self.poll(dict(slot, measurement=self.base))
        with self.assertRaisesRegex(ValueError, "predates"):
            self.poll(self.fresh_run(slot, rewrap=True))
        self.assertEqual(self.poll()["spent_episodes"], 0)

    def test_signature_alone_cannot_start_a_new_trial(self):
        card = {
            key: value
            for key, value in self.protocol.items()
            if not key.startswith("gateway_receipt")
        }
        path = self.root / "signature-only.json"
        fixtures.put(path, card)
        with self.assertRaisesRegex(ValueError, "real paired gateway receipt"):
            schedule(self.ledger, SimpleNamespace(card=path, attempt=None))
        summary = self.run.cli("decision-summary", "--card", path)
        self.assertEqual(summary["decision"], "not_enrolled")

    def test_unknown_target_prefixes_defer_without_claiming_zero_exposure(self):
        source = self.root / "sparse"
        shutil.copytree(self.root / "fixed", source)
        path = source / "dsh/runs/task/fixed/main/requests.jsonl"
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        for row in rows:
            if row["event"] == "dispatch":
                for key in ("roles", "messages_sha256", "wire_fields"):
                    row.pop(key, None)
        path.write_bytes(test_signature.encode_rows(rows))
        parent = self.run.cli(
            "record",
            "--run",
            source,
            "--arm",
            "fixed",
            "--config",
            source / "config.yaml",
            "--public-model",
            "public",
            "--strong",
            "A",
            "--hypothesis",
            "Check historical sparse prefix receipts",
        )["record_id"]
        report = self.run.cli(
            "signature",
            "--base",
            parent,
            "--prefixes",
            parent,
            "--candidate",
            self.candidate,
            "--space",
            self.space,
            "--upper",
            8,
        )
        target = report["by_task"]["task"]
        self.assertEqual(
            target["missing_by_reason"],
            {"unsupported_or_unidentifiable_wire_protocol": 1},
        )
        path = self.root / "sparse-signature.json"
        fixtures.put(path, report)
        card = {
            **self.protocol,
            "based_on": parent,
            "signature": path.name,
            "signature_sha256": digest(path.read_bytes()),
        }
        fixtures.put(self.card, card)
        result = self.poll()
        self.assertEqual((result["status"], result["spent_episodes"]), ("defer", 0))
        self.assertEqual(result["reason"], "insufficient target prefix coverage")
        summary = self.run.cli("decision-summary", "--card", self.card)
        self.assertEqual(
            summary["target_prefix_coverage"], {"observed": 0, "unknown": 1}
        )
        self.assertEqual(summary["reason"], result["reason"])

        # Current code distinguishes partial coverage from a fully observed non-match.
        target.update(observed=1, unknown=1)
        self.assertEqual(decision(card, report, [])["reason"], result["reason"])
        target.update(unknown=0)
        self.assertEqual(
            decision(card, report, [])["reason"], "no observed target predicate change"
        )

        # An already enrolled card predating coverage diagnostics replays its original reason.
        state = self.ledger.path.parent / "schedules/pilot/state.json"
        stored = fixtures.get(state)
        del stored["prefix_diagnostics_version"]
        fixtures.put(state, stored)
        frozen = state.read_bytes()
        self.assertEqual(self.poll()["reason"], "no observed target predicate change")
        replayed = self.run.cli("decision-summary", "--card", self.card)
        self.assertEqual(replayed["reason"], "no observed target predicate change")
        self.assertNotIn("target_prefix_coverage", replayed)
        self.assertEqual(state.read_bytes(), frozen)

    def test_staged_window_signature_checks_both_probe_routes(self):
        from test_pr14_contracts import v3_card

        card = {**self.protocol, **v3_card(), "search_stage_sha256": "c" * 64}
        node = card["tree_node"]
        node.update(
            family="trigger",
            class_id="window:1:8",
            config_sha256=self.report["candidate_sha256"],
        )
        receipt = card["allocator_receipt"]
        for option in [*receipt["candidates"], receipt["selected"]]:
            option.update(family=node["family"], class_id=node["class_id"])
        fixtures.put(self.card, card)
        _, _, report, parent = checked_protocol(self.ledger, self.card)
        self.assertEqual(report["candidate_sha256"], self.report["candidate_sha256"])
        stage = {"parent": {"measurement": self.base}}
        check_signature_scope(stage, report)
        with self.assertRaisesRegex(ValueError, "different stage prefixes"):
            check_signature_scope(stage, {**report, "prefixes": self.measured})
        # A narrowing window has the same two probe regions in reverse.
        action = report["action"]
        reverse = dict(
            action,
            before_upper=action["after_upper"],
            after_upper=action["before_upper"],
        )
        gateway_evidence(self.card, card, dict(report, action=reverse), parent)
        card.pop("gateway_receipt")
        fixtures.put(self.card, card)
        with self.assertRaisesRegex(ValueError, "real paired gateway receipt"):
            checked_protocol(self.ledger, self.card)

    def test_unrecorded_run_cannot_fill_a_new_slot(self):
        slot = self.poll()["next"]
        attempt = self.fresh_run(slot, launch_assignment="d" * 64)
        with self.assertRaisesRegex(ValueError, "launch and completion"):
            self.poll(attempt)
        self.assertEqual(self.poll()["spent_episodes"], 0)

    def test_scheduled_measurement_must_contain_one_task(self):
        slot = self.poll()["next"]
        attempt = self.fresh_run(slot, single_task=False)
        with self.assertRaisesRegex(ValueError, "exactly the assigned task"):
            self.poll(attempt)
        self.assertEqual(self.poll()["spent_episodes"], 0)

    def test_holdout_invalid_attempt_leaves_budget_unchanged(self):
        slot = self.poll()["next"]
        attempt = self.fresh_run(
            slot, status="runner_error", early=True, frozen_split="holdout"
        )
        with self.assertRaisesRegex(ValueError, "split"):
            self.poll(attempt)
        self.assertEqual(self.poll()["spent_episodes"], 0)
        self.assertEqual(self.poll()["invalid_attempts"], 0)

    def test_foreign_assignment_rejected_even_when_slot_and_config_match(self):
        slot = self.poll()["next"]
        foreign = {**slot, "assignment_id": "c" * 64}
        attempt = self.fresh_run(foreign)
        with self.assertRaisesRegex(ValueError, "next scheduled slot"):
            self.poll(attempt)
        with self.assertRaisesRegex(ValueError, "matching prospective assignment"):
            self.poll({**attempt, "assignment_id": slot["assignment_id"]})
        self.assertEqual(slot, self.poll()["next"])

    def test_repeat_cannot_relabel_an_already_charged_physical_execution(self):
        fixtures.put(self.card, dict(self.protocol, repeats=2, budget_episodes=8))
        step = self.poll()
        first_candidate = None
        for _ in range(4):
            attempt = self.fresh_run(step["next"])
            if attempt["role"] == "candidate" and attempt["task"] == "guard":
                first_candidate = attempt
            step = self.poll(attempt)
        self.assertEqual(step["next"]["repeat"], 2)
        new = self.fresh_run(step["next"])
        task, arm = "guard", "draft"
        src = (
            self.root
            / first_candidate["assignment_id"]
            / "dsh/runs"
            / task
            / arm
            / "main"
        )
        clone = self.root / new["assignment_id"]
        dst = clone / "dsh/runs" / task / arm / "main"
        for name in ("requests.jsonl", "result.json"):
            shutil.copyfile(src / name, dst / name)
        new["measurement"] = self.run.cli(
            "record",
            "--run",
            clone,
            "--arm",
            arm,
            "--config",
            clone / "config.yaml",
            "--public-model",
            "public",
            "--strong",
            "A",
            "--hypothesis",
            "same episode relabeled",
        )["record_id"]
        with self.assertRaisesRegex(ValueError, "physical episode reused"):
            self.poll(new)

    def test_legacy_empty_state_upgrades_but_nonempty_history_is_preserved(self):
        state = self.root / "ledger/schedules/pilot/state.json"
        old = {"card_sha256": digest(self.card.read_bytes()), "attempts": []}
        fixtures.put(state, old)
        plan = self.poll()
        self.assertEqual(plan, self.poll())
        self.assertIn("enrollment", fixtures.get(state))
        old["attempts"] = [{"historical": True}]
        fixtures.put(state, old)
        with self.assertRaisesRegex(ValueError, "retain as historical"):
            self.poll()
        self.assertEqual(fixtures.get(state), old)

    def test_legacy_failed_attempt_with_torn_request_log_can_be_replayed(self):
        slot = self.poll()["next"]
        attempt = self.fresh_run(slot, status="model_endpoint_error")
        log = (
            Path(attempt["invalid_run"])
            / "dsh"
            / "runs"
            / slot["task"]
            / attempt["arm"]
            / "main"
            / "requests.jsonl"
        )
        with log.open("ab") as stream:
            stream.write(b'\n{"event":')
        plan = self.poll(attempt)
        path = self.root / "ledger/schedules/pilot/state.json"
        state = fixtures.get(path)
        old = state["attempts"][0]
        self.assertEqual(old["usage"]["status"], "partial_dispatch_receipts")
        del old["usage"], old["termination"]
        fixtures.put(path, state)
        self.assertEqual(self.poll(attempt), plan)

    def test_paired_guard_loss_blocks_advance_despite_more_total_passes(self):
        card = dict(self.protocol, repeats=4, budget_episodes=16)
        history = []
        for rep in range(1, 5):
            baseline = rep in (1, 2)
            candidate = rep in (1, 2, 3, 4) and rep != 2
            for task, left, right in (
                ("guard", baseline, candidate),
                ("task", True, True),
            ):
                history.extend(
                    [
                        {
                            "repeat": rep,
                            "task": task,
                            "role": "baseline",
                            "valid": True,
                            "strict": left,
                            "seconds": 7,
                        },
                        {
                            "repeat": rep,
                            "task": task,
                            "role": "candidate",
                            "valid": True,
                            "strict": right,
                            "seconds": 7,
                        },
                    ]
                )
        result = decision(card, self.report, history)
        self.assertEqual(result["status"], "defer")
        self.assertEqual(result["repeat_tasks"], ["guard"])
        self.assertEqual(result["paired_by_task"]["guard"]["paired_regressions"], 1)
        self.assertEqual(result["paired_by_task"]["guard"]["candidate_passes"], 3)

    def test_guard_loss_and_uninformative_signature(self):
        pair = [
            {
                "task": "guard",
                "role": role,
                "repeat": 1,
                "valid": True,
                "strict": ok,
                "seconds": 7,
            }
            for role, ok in (("baseline", True), ("candidate", False))
        ]
        self.assertEqual(decision(self.protocol, self.report, pair)["status"], "drop")
        self.report["by_task"]["task"]["changed"] = 0
        self.assertEqual(decision(self.protocol, self.report, [])["status"], "defer")

    def test_structural_card_recomputes_scoped_signature(self):
        structural = {
            **self.report,
            "schema": "recipe-lab-edit-signature-v1",
            "value": 8,
            "fast": "B",
            "signal_evidence_sha256": digest(b"packet"),
        }
        report = self.root / "structural.json"
        fixtures.put(report, structural)
        packet = self.root / "packet.json"
        packet.write_text("{}", encoding="utf-8")
        fixtures.put(
            self.card,
            {
                **self.protocol,
                "signature": report.name,
                "signature_sha256": digest(report.read_bytes()),
                "signal_evidence": packet.name,
            },
        )
        with patch(
            "recipe_lab.evidence.schedule.signature", return_value=structural
        ) as verify:
            plan = self.poll()
        verify.assert_called_once()
        self.assertEqual(plan["status"], "run")


def test_full_development_cohort_is_covered_before_scoring():
    from recipe_lab.evidence import schedule
    from recipe_lab.search import stages

    tasks = ["one", "two", "three"]
    card = {
        "guard_task": "one",
        "target_task": "two",
        "repeats": 2,
        "budget_episodes": 12,
        "decisions": {"advance": "keep", "revise": "retry", "drop": "stop"},
        "_cohort": {
            "tasks": tasks,
            "strict_parents": [],
            "protected": [],
            "staged": True,
        },
    }
    report = {
        "base_config_sha256": "base",
        "candidate_sha256": "child",
        "by_task": {t: {"changed": int(t == "three"), "observed": 1} for t in tasks},
    }
    history = []
    for _ in range(stages.minimum_trial_episodes(2, len(tasks))):
        step = schedule.decision(card, report, history)
        assert step["status"] == "run"
        slot = step["next"]
        history.append(
            dict(
                slot,
                valid=True,
                seconds=1,
                strict=slot["task"] != "one" or slot["role"] == "baseline",
            )
        )
    assert len(history) == 12
    assert len({(r["task"], r["role"], r["repeat"]) for r in history}) == 12
    result = schedule.decision(
        card,
        report,
        history,
        feedback={
            "baseline_feedback": {"external": {"status": "insufficient_evidence"}}
        },
    )
    assert result["status"] == "defer" and result["objective_reward"] is None

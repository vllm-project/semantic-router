"""Exercise the ledger primitives and the development loop CLI surface."""

import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml
from recipe_lab import loop
from recipe_lab.core.loop_evidence import digest
from recipe_lab.evidence.decision_summary import requests_and_terminal


class LedgerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workspace = Path(tmp.name) / "ledger"
        self.ledger = loop.Ledger(self.workspace)

    def measurement(self, arm, seconds):
        return {
            "kind": "measurement",
            "split": "dev",
            "arm": arm,
            "recipe": "main",
            "public_model": "public",
            "strong_model": "A",
            "config": f"{arm}/config.yaml",
            "config_sha256": digest(f"{arm}".encode()),
            "agent_seconds": seconds,
            "hypothesis": "Probe tool use",
            "evidence": {},
            "cases": {},
        }

    def test_round_trip(self):
        first = self.ledger.append(self.measurement("fixed", 12.5))
        self.assertTrue(first["record_id"].startswith("rec-"))
        # Re-appending the identical measurement is a no-op, not a new row.
        again = self.ledger.append({k: v for k, v in first.items() if k != "record_id"})
        self.assertEqual(again, first)
        candidate = self.ledger.append(self.measurement("draft", 10))
        self.assertNotEqual(candidate["record_id"], first["record_id"])
        rows = self.ledger.rows()
        self.assertEqual(
            [r["record_id"] for r in rows],
            [first["record_id"], candidate["record_id"]],
        )
        # measure() resolves measurements by record id and rejects unknown ones.
        self.assertEqual(self.ledger.measure(first["record_id"]), first)
        with self.assertRaises(ValueError):
            self.ledger.measure("rec-unknown000")

    def test_tampered_ledger_is_rejected(self):
        self.ledger.append(self.measurement("fixed", 12.5))
        # Any rewrite without recomputing the fingerprint is refused.
        rows = [json.loads(line) for line in self.ledger.path.read_bytes().splitlines()]
        rows[0]["arm"] = "draft"
        self.ledger.path.write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            self.ledger.rows()

    def _graded_fixtures(self):
        """A real config file plus one physical episode (result + requests)."""
        run = self.workspace.parent / "run"
        folder = run / "dsh" / "runs" / "task" / "fixed" / "main"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "result.json").write_text(
            json.dumps({"termination": "natural_completion"}), encoding="utf-8"
        )
        (folder / "requests.jsonl").write_text(
            json.dumps({"event": "dispatch", "call": 1}) + "\n", encoding="utf-8"
        )
        config = run / "config.yaml"
        config.write_text(
            "version: v0.5\n"
            "entrypoints:\n"
            "  - model_names: [public]\n"
            "    recipe: main\n"
            "recipes:\n"
            "  - name: sibling\n"
            "  - name: main\n"
            "providers:\n"
            "  models:\n"
            "    - name: A\n",
            encoding="utf-8",
        )
        evidence = {
            str(folder / "result.json"): digest((folder / "result.json").read_bytes()),
            str(folder / "requests.jsonl"): digest(
                (folder / "requests.jsonl").read_bytes()
            ),
        }
        return config, evidence

    def test_relabelled_measurement_is_not_an_independent_comparison(self):
        config, evidence = self._graded_fixtures()

        def measurement(hypothesis):
            return {
                "kind": "measurement",
                "split": "dev",
                "arm": "fixed",
                "recipe": "main",
                "public_model": "public",
                "strong_model": "A",
                "config": str(config),
                "config_sha256": digest(config.read_bytes()),
                "hypothesis": hypothesis,
                "evidence": evidence,
                "cases": {},
            }

        first = self.ledger.append(measurement("first import"))
        second = self.ledger.append(measurement("Relabel the same physical run"))
        self.assertNotEqual(first["record_id"], second["record_id"])
        # Same physical episode (identical result/request fingerprints): a
        # relabelled re-import must not become an independent comparison.
        with self.assertRaises(ValueError):
            loop.compare(
                self.ledger,
                argparse.Namespace(
                    baseline=first["record_id"],
                    candidate=second["record_id"],
                    disposition=None,
                    reason=None,
                ),
            )

    def test_failed_publication_preserves_previous_ledger(self):
        self.ledger.append(self.measurement("fixed", 12.5))
        before = self.ledger.path.read_bytes()
        # A killed writer must leave the previous JSONL intact, including its
        # last line: publish the unchanged prefix and the new line atomically.
        with (
            patch.object(
                loop.os, "replace", side_effect=OSError("interrupted publish")
            ),
            self.assertRaises(OSError),
        ):
            self.ledger.append(self.measurement("draft", 10))
        self.assertEqual(before, self.ledger.path.read_bytes())
        leftovers = [
            p.name
            for p in self.workspace.iterdir()
            if p.name not in ("ledger.jsonl", "ledger.lock")
        ]
        self.assertEqual(leftovers, [])


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def get(path):
    return json.loads(path.read_bytes())


class LoopTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.workspace = self.root / "ledger"
        self.arm("fixed", "A", 12.5)
        self.arm("draft", "B", 10)

    def arm(self, arm, model, seconds):
        run = self.root / arm
        config = {
            "version": "v0.5",
            "entrypoints": [{"model_names": ["public"], "recipe": "main"}],
            "recipes": [
                {"name": "sibling"},
                {
                    "name": "main",
                    "decisions": [{"name": "fast", "modelRefs": [{"model": model}]}],
                },
            ],
            "providers": {
                "models": [
                    {"name": "A"},
                    {"name": "B", "provider_model_id": "B-upstream"},
                ]
            },
        }
        put(run / "config.yaml", config)
        spec = {
            "expected_criteria": ["delivered"],
            "instruction_sha256": "a" * 64,
            "judge": ["python", "judge.py"],
            "pinned_files": {"judge.py": "c" * 64},
            "image": "pinned-image",
            "author_agent_timeout_s": 99,
            "author_verifier_timeout_s": 10,
        }
        frozen = run / "dsh/frozen.json"
        put(
            frozen,
            {"replicates": 1, "cases": {"task": spec}, "runner_sha256": "d" * 64},
        )
        folder = run / "dsh/runs/task" / arm / "main"
        observed = {
            "model": "public",
            "arm": arm,
            "prompt_sha256": "a" * 64,
            "official_agent_timeout_s": 99,
            "official_verifier_timeout_s": 10,
        }
        put(
            folder / "protocol.json",
            dict(
                **observed,
                runner_sha256="d" * 64,
                verified_task_packet_sha256=digest(frozen.read_bytes()),
                image="pinned-image",
                dsh_version="stock",
                provider_impl_sha256="1" * 64,
                request_limit=None,
                configured_output_cap=None,
                manual_retries=False,
                prompt_mutations=False,
                docker_network="none",
                framework="verifier",
                declared_environment={},
                applied_cpus=2,
                applied_memory_mb=1024,
                storage="overlay",
            ),
        )
        put(
            folder / "provider.json",
            [
                {
                    "id": "agent-default-model",
                    "config": {"provider": "source", "model": "public"},
                },
                {
                    "id": "llm-pi-ai",
                    "config": {
                        "providers": {
                            "source": {
                                "models": [{"id": "public", "contextWindow": 131072}]
                            }
                        }
                    },
                },
            ],
        )
        grade = {"correct": True, "criteria": {"delivered": {"passed": True}}}
        put(folder / "grade/score.json", grade)
        put(
            folder / "result.json",
            dict(
                **observed,
                grade=grade,
                judge_exit=0,
                judge_sha256="c" * 64,
                agent_seconds=seconds,
                model_requests=1,
                termination="natural_completion",
            ),
        )
        requests = [
            {"event": "dispatch", "call": 1, "model": "public", "last_role": "tool"},
            {
                "event": "response",
                "call": 1,
                "http": 200,
                "done": True,
                "selected_model": model,
                "returned_model": "B-upstream" if model == "B" else "A",
                "elapsed_s": 1.23,
            },
        ]
        (folder / "requests.jsonl").write_text(
            "\n".join(map(json.dumps, requests)) + "\n", encoding="utf-8"
        )
        put(
            run / f"dsh/bindings/task/{arm}.json",
            {
                "model": "public",
                "client_window": 131072,
                "active_runtime_hash": "e" * 64,
                "source_sha256": digest((run / "config.yaml").read_bytes()),
            },
        )

    def cli(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            loop.main(["--workspace", str(self.workspace), *map(str, args)])
        return json.loads(output.getvalue())

    def record(self, arm, *extra):
        run = self.root / arm
        return self.cli(
            "record",
            "--run",
            run,
            "--arm",
            arm,
            "--config",
            run / "config.yaml",
            "--public-model",
            "public",
            "--strong",
            "A",
            "--hypothesis",
            "Probe tool use",
            *extra,
        )["record_id"]

    def test_round_trip(self):
        base = self.record("fixed")
        self.assertEqual(base, self.record("fixed"))
        candidate = self.record("draft", "--based-on", base)
        comparison = self.cli(
            "compare",
            "--baseline",
            base,
            "--candidate",
            candidate,
            "--disposition",
            "advance-to-holdout",
            "--reason",
            "Matched pass, shorter on dev.",
        )
        self.assertEqual(
            comparison["jointly_correct"]["task"],
            {"baseline_seconds": 12.5, "candidate_seconds": 10},
        )
        self.assertEqual(len(loop.Ledger(self.workspace).rows()), 3)
        context = self.cli("next")
        self.assertEqual(len(context["measurements"]), 2)
        self.assertIn(
            "e7b-tool-progress", [case["id"] for case in context["references"]]
        )
        self.assertEqual(self.cli("next"), context)
        self.assertEqual(
            context["measurements"][1]["cases"]["task"]["returned_models"],
            {"B-upstream": 1},
        )

    def no_submission(
        self,
        reason="agent_step_limit",
        *,
        residual=b"",
        posthoc=None,
        validation_events=None,
        **overrides,
    ):
        root = self.root / "fixed/dsh"
        folder = root / "runs/task/fixed/main"
        seconds = 100 if reason == "timeout" else 12.5
        task = {
            "instance_id": "task",
            "outcome": "failed",
            "termination_reason": reason,
            "duration_seconds": seconds,
            "has_patch": bool(residual),
            "patch_bytes": len(residual),
            **overrides,
        }
        status = {
            "termination_reason": reason,
            "timed_out": reason == "timeout",
            "patch": "exported" if residual else "no_changes",
        }
        (folder / "model.patch").write_bytes(residual)
        names = ["task-result.json", "dsh-run-status.json", "model.patch"]
        if validation_events is not None:
            task["session_id"] = "run"
            task["topology"] = {
                "session_id": "run",
                "agent_ids": ["lead-id"],
                "agent_roles": {"lead-id": "lead"},
            }
            status["exit_code"] = 1
            status["failure"] = {
                "reason": reason,
                "session_id": "lead-id",
                "message": self.validation_message,
            }
            (folder / "dsh.stdout.log").write_text(
                "\n".join(map(json.dumps, validation_events)), encoding="utf-8"
            )
            names.append("dsh.stdout.log")
        put(folder / "task-result.json", task)
        put(folder / "dsh-run-status.json", status)
        if posthoc is not None:
            report = b'{"verifier": "independent"}'
            (folder / "posthoc-report.json").write_bytes(report)
            put(
                folder / "posthoc.json",
                {
                    "instance_id": "task",
                    "patch_sha256": digest(residual),
                    "judge_exit": 0,
                    "report_sha256": digest(report),
                    "score": {
                        "correct": True,
                        "criteria": [{"name": "delivered", "passed": True}],
                    },
                    **posthoc,
                },
            )
            names.extend(["posthoc.json", "posthoc-report.json"])
        (folder / "grade/score.json").unlink(missing_ok=True)
        result = get(folder / "result.json")
        for key in ("grade", "judge_exit", "judge_sha256"):
            result.pop(key, None)
        put(
            folder / "result.json",
            dict(result, termination=reason, agent_seconds=seconds),
        )
        frozen = root / "frozen.json"
        packet = get(frozen)
        packet["planned_tasks"] = ["task"]
        packet["cases"]["task"]["undelivered"] = {
            name: digest((folder / name).read_bytes()) for name in names
        }
        put(frozen, packet)
        for arm in ("fixed", "draft"):
            proto = self.root / arm / "dsh/runs/task" / arm / "main/protocol.json"
            data = get(proto)
            if arm == "fixed":
                data["verified_task_packet_sha256"] = digest(frozen.read_bytes())
            put(proto, dict(data, framework="agentbench"))
        return folder

    def test_unsubmitted_budget_stop_counts_as_a_loss_without_a_judge(self):
        folder = self.no_submission()
        base = self.record("fixed")
        row = loop.Ledger(self.workspace).measure(base)
        case = row["cases"]["task"]
        self.assertFalse(case["correct"])
        self.assertIsNone(case["total"])
        self.assertEqual(case["grade_status"], "not_run_no_submission")
        self.assertEqual(case["seconds"], 12.5)
        _, _, terminal = requests_and_terminal(row, "task")
        self.assertEqual(terminal["termination"], "agent_step_limit")
        case.pop("grade_status")
        with self.assertRaisesRegex(ValueError, "disagrees with measurement"):
            requests_and_terminal(row, "task")
        case["grade_status"] = "not_run_no_submission"
        candidate = self.record("draft", "--based-on", base)
        comparison = self.cli("compare", "--baseline", base, "--candidate", candidate)
        self.assertEqual(comparison["wins"], ["task"])
        self.assertEqual(comparison["jointly_correct"], {})
        (folder / "model.patch").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            loop.verify(row)
        with self.assertRaises(SystemExit):
            self.record("fixed")

    validation_message = (
        "Repeated invalid tool call read: invalid arguments: missing path"
    )

    def validation_events(self, *, result_count=8):
        events = [{"type": "session", "sessionId": "lead-id"}]
        error = "Error: invalid arguments: missing path"
        for i in range(result_count):
            invalid = i in (1, 3, 5, 7)
            events.append({"type": "tool_call", "callId": str(i), "tool": "read"})
            events.append(
                {
                    "type": "tool_result",
                    "callId": str(i),
                    "status": "error" if invalid else "completed",
                    "result": error if invalid else "ok",
                }
            )
        events.append(
            {
                "type": "status",
                "phase": "turn_end",
                "reason": {
                    "kind": "error",
                    "error": {"message": self.validation_message},
                },
            }
        )
        return events

    def test_validation_stop_keeps_strict_loss_and_separate_diagnostic(self):
        folder = self.no_submission(
            "validation_error_loop",
            validation_events=self.validation_events(),
            residual=b"fix",
            posthoc={},
        )
        base = self.record("fixed")
        row = loop.Ledger(self.workspace).measure(base)
        case = row["cases"]["task"]
        self.assertFalse(case["correct"])
        self.assertTrue(case["posthoc_grade"]["correct"])
        _, _, terminal = requests_and_terminal(row, "task")
        self.assertEqual(terminal["termination"], "validation_error_loop")
        candidate = self.record("draft", "--based-on", base)
        comparison = self.cli("compare", "--baseline", base, "--candidate", candidate)
        self.assertEqual(comparison["wins"], ["task"])
        counts = comparison["delivery"]["baseline"]
        self.assertEqual(counts["agent_stops"], 1)
        self.assertEqual(counts["budget_stops"], 0)
        self.assertEqual(counts["posthoc_passes"], 1)
        (folder / "dsh.stdout.log").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            loop.verify(row)

    def test_validation_stop_requires_pinned_matching_session_and_repeated_errors(self):
        self.no_submission("validation_error_loop")
        with self.assertRaises(SystemExit):
            self.record("fixed")
        for index, change in (
            (0, {"sessionId": "other"}),
            (3, {"tool": "other"}),
            (4, {"callId": "unknown"}),
            (4, {"result": "Error: unrelated"}),
            (-1, {"reason": {"kind": "stop"}}),
        ):
            with self.subTest(change=change):
                events = self.validation_events()
                events[index].update(change)
                self.no_submission("validation_error_loop", validation_events=events)
                with self.assertRaises(SystemExit):
                    self.record("fixed")

    def test_validation_stop_without_patch_requires_the_bridge_window(self):
        # Two extra successes push the first error outside the final window.
        self.no_submission(
            "validation_error_loop",
            validation_events=self.validation_events(result_count=10),
        )
        with self.assertRaises(SystemExit):
            self.record("fixed")
        self.no_submission(
            "validation_error_loop", validation_events=self.validation_events()
        )
        row = loop.Ledger(self.workspace).measure(self.record("fixed"))
        self.assertEqual(row["cases"]["task"]["grade_status"], "not_run_no_submission")

    def test_residual_patch_can_be_recorded_without_a_verdict(self):
        self.no_submission(residual=b"unfinished")
        row = loop.Ledger(self.workspace).measure(self.record("fixed"))
        case = row["cases"]["task"]
        self.assertEqual(case["grade_status"], "not_run_residual_patch")
        self.assertEqual(case["patch_sha256"], digest(b"unfinished"))
        self.assertFalse(case["correct"])
        self.assertNotIn("posthoc_grade", case)

    def test_posthoc_success_preserves_the_delivery_failure(self):
        folder = self.no_submission("max_tokens", residual=b"fix", posthoc={})
        base = self.record("fixed")
        row = loop.Ledger(self.workspace).measure(base)
        case = row["cases"]["task"]
        self.assertFalse(case["correct"])
        self.assertIsNone(case["passed"])
        self.assertIsNone(case["total"])
        self.assertEqual(
            case["posthoc_grade"],
            {"correct": True, "passed": 1, "total": 1, "failed": []},
        )
        _, _, terminal = requests_and_terminal(row, "task")
        self.assertEqual(terminal["termination"], "max_tokens")
        candidate = self.record("draft", "--based-on", base)
        comparison = self.cli("compare", "--baseline", base, "--candidate", candidate)
        self.assertEqual(comparison["wins"], ["task"])
        self.assertEqual(comparison["jointly_correct"], {})
        self.assertEqual(
            comparison["delivery"]["baseline"],
            {
                "tasks": 1,
                "strict_passes": 0,
                "budget_stops": 1,
                "residual_patches": 1,
                "posthoc_graded": 1,
                "posthoc_passes": 1,
            },
        )
        (folder / "posthoc-report.json").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            loop.verify(row)
        with self.assertRaises(SystemExit):
            self.record("fixed")

    def test_failed_posthoc_grade_and_missing_report(self):
        score = {"correct": False, "criteria": [{"name": "delivered", "passed": False}]}
        folder = self.no_submission(residual=b"unfinished", posthoc={"score": score})
        row = loop.Ledger(self.workspace).measure(self.record("fixed"))
        diagnostic = row["cases"]["task"]["posthoc_grade"]
        self.assertFalse(diagnostic["correct"])
        self.assertEqual(diagnostic["failed"], ["delivered"])
        (folder / "posthoc-report.json").unlink()
        with self.assertRaises(SystemExit):
            self.record("fixed")

    def test_posthoc_requires_a_matching_patch_report_and_complete_grade(self):
        for residual, posthoc in (
            (b"", {}),
            (b"fix", {"instance_id": "other"}),
            (b"fix", {"patch_sha256": digest(b"other")}),
            (b"fix", {"report_sha256": digest(b"other")}),
            (b"fix", {"judge_exit": 1}),
            (b"fix", {"score": {"correct": True, "criteria": []}}),
        ):
            with self.subTest(residual=residual, posthoc=posthoc):
                self.no_submission(residual=residual, posthoc=posthoc)
                with self.assertRaises(SystemExit):
                    self.record("fixed")

    def test_unsubmitted_timeout_and_invalid_execution(self):
        self.no_submission("timeout")
        self.record("fixed")
        for reason, overrides in (
            ("agent_startup_timeout", {}),
            ("harness_error", {}),
            ("timeout", {"error": "cleanup failed"}),
            ("agent_step_limit", {"has_patch": True}),
            ("max_tokens", {"residual": b"fix", "patch_bytes": 1}),
        ):
            self.no_submission(reason, **overrides)
            with self.assertRaises(SystemExit):
                self.record("fixed")
        folder = self.no_submission()
        receipts = folder / "requests.jsonl"
        rows = [json.loads(line) for line in receipts.read_bytes().splitlines()]
        rows[-1].update(done=False, http=503)
        receipts.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.record("fixed")

    def test_record_refuses_a_smaller_or_duplicated_planned_scope(self):
        frozen = self.root / "fixed/dsh/frozen.json"
        for tasks in (["task", "missing"], ["task", "task"]):
            put(frozen, dict(get(frozen), planned_tasks=tasks))
            proto = frozen.parent / "runs/task/fixed/main/protocol.json"
            put(
                proto,
                dict(
                    get(proto), verified_task_packet_sha256=digest(frozen.read_bytes())
                ),
            )
            with self.assertRaises(SystemExit):
                self.record("fixed")

    def test_record_keeps_the_harness_request_log(self):
        harness = self.root / "fixed" / "requests.jsonl"
        harness.write_text(
            json.dumps(
                {
                    "request_id": "req-1",
                    "input_tokens": 120,
                    "output_tokens": 11,
                    "status_code": 200,
                    "latency_seconds": 1.23,
                    "response_headers": {
                        "x-vsr-replay-id": "rp-1",
                        "x-vsr-selected-model": "A",
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        record = self.record("fixed")
        row = loop.Ledger(self.workspace).measure(record)
        self.assertIn(str(harness.resolve()), row["evidence"])
        model = row["execution_usage"]["by_model"]["A"]
        self.assertEqual(model["roles"], ["strong"])
        self.assertEqual(model["input_tokens"]["total"], 120)
        self.assertIsNone(model["cache_read_tokens"]["total"])
        loop.verify_evidence(row)

    def test_working_proposal_targets_only_public_recipe(self):
        base = self.record("fixed")
        parent = get(self.root / "fixed/config.yaml")
        replacement = get(self.root / "draft/config.yaml")["recipes"][1]
        prop, out = self.root / "recipe.yaml", self.root / "candidate.yaml"
        put(prop, replacement)
        receipt = self.cli("propose", "--base", base, "--recipe", prop, "--out", out)
        self.assertEqual(receipt["config_sha256"], digest(out.read_bytes()))
        parent["recipes"][1] = replacement
        self.assertEqual(yaml.safe_load(out.read_bytes()), parent)
        with self.assertRaises(SystemExit):
            self.cli("propose", "--base", base, "--recipe", prop, "--out", out)
        put(prop, {"name": "sibling"})
        with self.assertRaises(SystemExit):
            self.cli(
                "propose",
                "--base",
                base,
                "--recipe",
                prop,
                "--out",
                self.root / "bad.yaml",
            )

    def test_propose_materializes_each_structural_space(self):
        config_path = self.root / "fixed/config.yaml"
        config = get(config_path)
        config["recipes"][1] = {
            "name": "main",
            "strategy": "priority",
            "candidate_requirements": {
                "capabilities": "declared",
                "context": "known_limits",
            },
            "signals": {
                "systemone": [
                    {
                        "name": "task",
                        "question": {
                            "type": "choice",
                            "choices": [{"key": "code"}, {"key": "stem"}],
                        },
                        "predicate": {"gte": 0.5},
                    }
                ]
            },
            "projections": {
                "scores": [
                    {
                        "name": "difficulty",
                        "method": "weighted_sum",
                        "inputs": [
                            {
                                "type": "systemone",
                                "name": "task:code",
                                "weight": 1,
                                "value_source": "raw",
                            }
                        ],
                    }
                ],
                "mappings": [
                    {
                        "name": "effort",
                        "source": "difficulty",
                        "method": "threshold_bands",
                        "outputs": [
                            {"name": "low", "lt": 0.4},
                            {"name": "high", "gte": 0.4},
                        ],
                    }
                ],
            },
            "decisions": [
                {
                    "name": "code",
                    "priority": 450,
                    "algorithm": {"type": "static", "minimum_candidates": 1},
                    "modelRefs": [{"model": "A"}],
                    "rules": {
                        "operator": "AND",
                        "conditions": [
                            {"type": "systemone", "name": "task", "label": "code"}
                        ],
                    },
                },
                {
                    "name": "middle",
                    "priority": 300,
                    "algorithm": {"type": "static"},
                    "modelRefs": [{"model": "A"}],
                    "rules": {
                        "operator": "AND",
                        "conditions": [
                            {"type": "systemone", "name": "task", "label": "stem"}
                        ],
                    },
                },
                {
                    "name": "default",
                    "priority": 10,
                    "algorithm": {"type": "static"},
                    "modelRefs": [{"model": "B"}],
                },
            ],
        }
        put(config_path, config)
        base_sha = digest(config_path.read_bytes())
        binding = self.root / "fixed/dsh/bindings/task/fixed.json"
        put(binding, {**get(binding), "source_sha256": base_sha})
        base = self.record("fixed")
        spaces = {
            "priority": (
                {
                    "schema": "recipe-lab-priority-space-v1",
                    "action": "decision_priority",
                    "base_config_sha256": base_sha,
                    "public_model": "public",
                    "recipe": "main",
                    "decision": "middle",
                    "allowed_priorities": [451],
                },
                ["--decision-priority", "451"],
            ),
            "choice": (
                {
                    "schema": "recipe-lab-choice-space-v1",
                    "action": "choice_label",
                    "base_config_sha256": base_sha,
                    "public_model": "public",
                    "recipe": "main",
                    "decision": "code",
                    "signal": "task",
                    "before_label": "code",
                    "allowed_labels": ["stem"],
                },
                ["--choice-label", "stem"],
            ),
            "projection": (
                {
                    "schema": "recipe-lab-projection-space-v1",
                    "action": "projection_boundary",
                    "base_config_sha256": base_sha,
                    "public_model": "public",
                    "recipe": "main",
                    "mapping": "effort",
                    "upper_band": "low",
                    "lower_band": "high",
                    "before": 0.4,
                    "allowed_values": [0.2],
                },
                ["--projection-band", "0.2"],
            ),
        }
        for name, (space, flags) in spaces.items():
            with self.subTest(name=name):
                path = self.root / f"{name}-space.json"
                put(path, space)
                out = self.root / f"{name}-candidate.yaml"
                self.cli(
                    "propose",
                    "--base",
                    base,
                    "--space",
                    path,
                    *flags,
                    "--out",
                    out,
                )
                recipe = yaml.safe_load(out.read_bytes())["recipes"][1]
                if name == "priority":
                    self.assertEqual(
                        next(
                            lane["priority"]
                            for lane in recipe["decisions"]
                            if lane["name"] == "middle"
                        ),
                        451,
                    )
                elif name == "choice":
                    self.assertEqual(
                        recipe["decisions"][0]["rules"]["conditions"][0]["label"],
                        "stem",
                    )
                else:
                    self.assertEqual(
                        recipe["projections"]["mappings"][0]["outputs"],
                        [{"name": "low", "lt": 0.2}, {"name": "high", "gte": 0.2}],
                    )

    def test_native_output_limit_uses_strict_grade_and_the_final_client_call(self):
        folder = self.root / "fixed/dsh/runs/task/fixed/main"
        req = folder / "requests.jsonl"
        first, reply = [json.loads(line) for line in req.read_bytes().splitlines()]
        # The first reply finishes last in the log. Only call 2 is the final dispatch.
        rows = [
            first,
            {**first, "call": 2},
            dict(reply, call=2, finish="length"),
            dict(reply, finish="stop", usage={"completion_tokens": 999}),
        ]
        req.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        score = {"correct": False, "criteria": {"delivered": {"passed": False}}}
        put(folder / "grade/score.json", score)
        put(
            folder / "result.json",
            dict(
                get(folder / "result.json"),
                grade=score,
                termination="native_output_limit",
                model_requests=2,
            ),
        )
        self.record("draft")
        self.assertNotIn(
            "strict_failure_native_output_limit", self.cli("next")["symptoms"]
        )
        self.record("fixed")
        ctx = self.cli("next")
        self.assertIn("strict_failure_native_output_limit", ctx["symptoms"])
        last = ctx["measurements"][-1]["cases"]["task"]["terminal"]
        self.assertEqual((last["last_call"], last["finish_reason"]), (2, "length"))
        self.assertEqual(last["explicit_request_limits"], {})
        for key in ("completion_tokens", "reasoning_tokens", "upstream_request_limits"):
            self.assertIsNone(last[key])

    def test_corrupt_or_incomplete_receipts_rejected(self):
        f = self.root / "fixed/dsh/runs/task/fixed/main"
        for name, value in [
            ("grade/score.json", {"correct": False, "criteria": {}}),
            ("requests.jsonl", {"event": "dispatch", "call": 1}),
        ]:
            with self.subTest(name=name):
                path = f / name
                original = path.read_bytes()
                put(path, value)
                with self.assertRaises(SystemExit):
                    self.record("fixed")
                path.write_bytes(original)
        (self.root / "fixed/config.yaml").write_bytes(
            (self.root / "draft/config.yaml").read_bytes()
        )
        with self.assertRaises(SystemExit):
            self.record("fixed")

    def test_no_holdout_content_in_next_and_no_tuning_from_holdout(self):
        hidden = self.record("draft", "--split", "holdout")
        self.assertEqual(self.cli("next")["measurements"], [])
        with self.assertRaises(SystemExit):
            self.record("fixed", "--based-on", hidden)

    def test_frozen_split_binds_import_and_historical_readback(self):
        src = self.root / "draft/dsh"
        frozen = src / "frozen.json"
        put(frozen, {**get(frozen), "split": "holdout"})
        protocol = src / "runs/task/draft/main/protocol.json"
        put(
            protocol,
            {
                **get(protocol),
                "verified_task_packet_sha256": digest(frozen.read_bytes()),
            },
        )
        with (
            patch(
                "recipe_lab.core.loop_evidence.episode",
                side_effect=AssertionError("read holdout"),
            ),
            self.assertRaises(SystemExit),
        ):
            self.record("draft", "--split", "dev")
        hidden = self.record("draft")
        self.assertEqual(self.record("draft", "--split", "holdout"), hidden)
        ledger = loop.Ledger(self.workspace)
        sealed = ledger.measure(hidden)
        self.assertEqual(sealed["split"], "holdout")
        # Simulate an older importer accepting the same sealed packet as development.
        stale = ledger.append({**sealed, "split": "dev"})["record_id"]
        base = self.record("fixed")
        ledger.append(
            {"kind": "comparison", "split": "dev", "baseline": base, "candidate": stale}
        )
        original = ledger.path.read_bytes()
        context = self.cli("next")
        self.assertEqual([r["record_id"] for r in context["measurements"]], [base])
        self.assertIn("frozen task packet", context["excluded_measurements"][stale])
        self.assertEqual(context["comparisons"], [])
        with self.assertRaises(SystemExit):
            self.cli("compare", "--baseline", base, "--candidate", stale)
        self.assertEqual(ledger.path.read_bytes(), original)

    def test_unrecognized_frozen_split_is_refused_before_accessing_cases(self):
        frozen = self.root / "draft/dsh/frozen.json"
        for value in ("test", "", None):
            with self.subTest(value=value):
                put(frozen, {**get(frozen), "split": value})
                with (
                    patch(
                        "recipe_lab.core.loop_evidence.episode",
                        side_effect=AssertionError("read cases"),
                    ),
                    self.assertRaises(SystemExit),
                ):
                    self.record("draft")
        self.assertFalse(loop.Ledger(self.workspace).path.exists())

    def test_relabelled_measurement_is_not_an_independent_comparison(self):
        first = self.record("fixed")
        second = self.record("fixed", "--hypothesis", "Relabel the same physical run")
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            self.cli("compare", "--baseline", first, "--candidate", second)

    def test_runner_failure_cannot_become_a_strict_success(self):
        result = self.root / "fixed/dsh/runs/task/fixed/main/result.json"
        initial = get(result)
        for failure in (
            {"runner_error": "workspace mount failed"},
            {"termination": "grader_error"},
        ):
            put(result, {**initial, **failure})
            with self.subTest(failure=failure), self.assertRaises(
                SystemExit
            ), redirect_stderr(io.StringIO()):
                self.record("fixed")
        self.assertEqual(loop.Ledger(self.workspace).rows(), [])

    def test_model_endpoint_abort_never_records_even_if_grader_completes(self):
        self.record("fixed")
        ledger = loop.Ledger(self.workspace)
        before = ledger.path.read_bytes()
        folder = self.root / "draft/dsh/runs/task/draft/main"
        for passed in (False, True):
            with self.subTest(passed=passed):
                grade = {
                    "correct": passed,
                    "criteria": {"delivered": {"passed": passed}},
                }
                put(folder / "grade/score.json", grade)
                result = get(folder / "result.json")
                put(
                    folder / "result.json",
                    {**result, "grade": grade, "termination": "model_endpoint_error"},
                )
                errors = io.StringIO()
                with self.assertRaises(SystemExit), redirect_stderr(errors):
                    self.record("draft")
                self.assertIn("model_endpoint_error", errors.getvalue())
                self.assertEqual(ledger.path.read_bytes(), before)

    def test_legacy_endpoint_abort_is_excluded_from_proposal_and_comparison(self):
        base = self.record("fixed")
        result = self.root / "draft/dsh/runs/task/draft/main/result.json"
        put(result, {**get(result), "termination": "model_endpoint_error"})
        # Previous importers accepted a valid grade regardless of the stop reason.
        with patch("recipe_lab.core.loop_evidence.check_termination"):
            stale = self.record("draft")
        ledger = loop.Ledger(self.workspace)
        ledger.append(
            {
                "kind": "comparison",
                "split": "dev",
                "baseline": base,
                "candidate": stale,
                "wins": ["task"],
                "losses": [],
                "jointly_correct": {},
                "disposition": None,
                "reason": None,
            }
        )
        before = ledger.path.read_bytes()
        context = self.cli("next")
        self.assertEqual([row["record_id"] for row in context["measurements"]], [base])
        self.assertIn("model_endpoint_error", context["excluded_measurements"][stale])
        self.assertEqual(context["comparisons"], [])
        for command in (
            ("compare", "--baseline", stale, "--candidate", base),
            ("compare", "--baseline", base, "--candidate", stale),
            (
                "propose",
                "--base",
                stale,
                "--recipe",
                result,
                "--out",
                self.root / "new.yaml",
            ),
        ):
            with self.subTest(command=command):
                errors = io.StringIO()
                with self.assertRaises(SystemExit), redirect_stderr(errors):
                    self.cli(*command)
                self.assertIn("model_endpoint_error", errors.getvalue())
        self.assertEqual(ledger.path.read_bytes(), before)
        self.assertFalse((self.root / "new.yaml").exists())

    def test_history_warnings_keep_a_legacy_terminal_reason_non_fatal(self):
        # Historical ledgers can carry a transient terminal reason that the
        # importer accepted at the time. Read-only ancestry records the warning;
        # comparisons and proposals still reject the measurement.
        row = {
            "evidence": {},
            "cases": {"mvcc": {"termination": "model_endpoint_error"}},
        }
        warnings = loop.history_warnings(row)
        self.assertEqual(len(warnings), 1)
        self.assertIn("model_endpoint_error", str(warnings[0]))
        with self.assertRaises(ValueError):
            loop.verify(row)
        self.assertIsNone(loop.verify_evidence(row))

    def test_recovered_transport_error_and_author_deadline_remain_measurements(self):
        folder = self.root / "draft/dsh/runs/task/draft/main"
        receipts = folder / "requests.jsonl"
        first, reply = [json.loads(line) for line in receipts.read_bytes().splitlines()]
        receipts.write_text(
            "\n".join(
                map(
                    json.dumps,
                    [
                        first,
                        {"event": "response", "call": 1, "http": 429, "done": False},
                        {**first, "call": 2},
                        {**reply, "call": 2},
                    ],
                )
            )
            + "\n",
            encoding="utf-8",
        )
        result = get(folder / "result.json")
        put(folder / "result.json", {**result, "model_requests": 2})
        recovered = self.record("draft")
        fixed = self.root / "fixed/dsh/runs/task/fixed/main/result.json"
        put(fixed, {**get(fixed), "termination": "official_agent_timeout"})
        deadline = self.record("fixed")
        outcomes = self.cli("next")["measurements"]
        self.assertEqual([row["record_id"] for row in outcomes], [recovered, deadline])
        self.assertEqual(outcomes[0]["cases"]["task"]["incomplete_responses"], 1)

    def test_mismatched_window_and_changed_evidence_block_comparison(self):
        base = self.record("fixed")
        binding = self.root / "draft/dsh/bindings/task/draft.json"
        put(binding, {**get(binding), "client_window": 1000})
        with self.assertRaises(SystemExit):
            self.record("draft")
        provider = self.root / "draft/dsh/runs/task/draft/main/provider.json"
        config = get(provider)
        config[1]["config"]["providers"]["source"]["models"][0]["contextWindow"] = 1000
        put(provider, config)
        candidate = self.record("draft")
        with self.assertRaises(SystemExit):
            self.cli("compare", "--baseline", base, "--candidate", candidate)
        put(binding, {})
        with self.assertRaises(SystemExit):
            self.cli("next")

    def test_incomplete_stream_retained_but_complete_stream_requires_model_identity(
        self,
    ):
        path = self.root / "draft/dsh/runs/task/draft/main/requests.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[-1].pop("returned_model")

        def write():
            path.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")

        write()
        with self.assertRaises(SystemExit):
            self.record("draft")
        rows[-1].update(done=False, selected_model=None, elapsed_s=300.0)
        write()
        self.record("draft")
        self.assertIn("active_stream_cutoff", self.cli("next")["symptoms"])

    def test_failed_publication_preserves_previous_ledger(self):
        self.record("fixed")
        before = (self.workspace / "ledger.jsonl").read_bytes()
        with patch.object(
            loop.os, "replace", side_effect=OSError("interrupted publish")
        ), self.assertRaises(SystemExit):
            self.record("draft")
        self.assertEqual(before, (self.workspace / "ledger.jsonl").read_bytes())


if __name__ == "__main__":
    unittest.main()

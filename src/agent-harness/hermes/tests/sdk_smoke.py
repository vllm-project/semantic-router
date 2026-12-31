"""Opt-in command and event checks with the pinned Hermes SDK's in-process host."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hermes_sdk import model, skill, subagent, tool, turn
from hermes_sdk.testing import FakeServices, TestHost

from .. import plugin
from .test_routing import DecisionCase, answer


class HermesCommandsTest(DecisionCase):
    def setUp(self):
        super().setUp()
        self.parent = self._testMethodName
        self.saved = "vsr"
        self.backends = SimpleNamespace(
            selected=lambda family: self.saved,
            config=lambda name: self.config,
        )
        services = FakeServices(session_id=self.parent, backends=self.backends)
        self.host = self.enterContext(TestHost(plugin, services=services))

    def command(self, text=""):
        return self.host.run_command("vsr", text)

    def record_child(self):
        self.host.fire_hook(
            subagent.started,
            {
                "parent_session_id": self.parent,
                "child_session_id": self.parent + "-child",
                "child_subagent_id": "existing",
                "child_goal": "private goal",
            },
        )
        self.host.fire_hook(
            tool.finished,
            {
                "tool_name": "delegate_task",
                "session_id": self.parent,
                "args": {},
                "result": {"status": "dispatched", "subagent_ids": ["existing"]},
            },
        )

    def test_first_run_and_usage_stay_local(self):
        with patch("socket.getaddrinfo", side_effect=AssertionError("network access")):
            help_text = self.command()
            self.assertIn("/vsr status", help_text)
            self.assertIn("/vsr doctor", help_text)
            self.assertIn("/vsr preview", help_text)
            for args in (
                "preview",
                "preview   ",
                "unknown private",
                "status extra",
                "doctor private",
                "details private",
            ):
                with self.subTest(args=args):
                    usage = self.command(args)
                    self.assertIn("/vsr preview <goal>", usage)
                    self.assertNotIn("private", usage)
        self.assertFalse(self.calls)

    def probe(self, reply):
        self.replies["Read the HTTP port from config.yaml"] = reply
        return self.command("doctor")

    def test_doctor_sends_one_fixed_goal_and_preserves_the_receipt(self):
        self.record_child()
        before = self.command()
        result = self.probe((200, answer("light")))
        for field in (
            "Saved backend: vsr",
            "Decision: OK",
            "light -> small",
            "strong -> large",
            "Generation: not observed",
            "Child model access is not tested",
            "Next: /vsr preview",
        ):
            self.assertIn(field, result)
        self.assertNotIn("credentials", result)
        self.assertNotIn("hermes -p", result)
        self.assertNotIn(self.config["endpoint"], result)
        self.assertNotIn("existing", result)
        self.assertEqual(self.command(), before)
        [(path, body)] = self.calls
        self.assertEqual(path, "/v1/decisions")
        self.assertEqual(set(body), {"state", "questions", "model"})
        self.assertEqual(body["state"], "Read the HTTP port from config.yaml")
        self.assertEqual(body["model"], "judge")

    def test_doctor_skips_an_inactive_backend(self):
        self.saved = "default"
        result = self.command("doctor")
        self.assertIn("Saved backend: default", result)
        self.assertIn("skipped", result)
        self.assertIn("new chat", result)
        self.assertNotIn("Next: /vsr preview", result)
        self.assertFalse(self.calls)

    def test_effort_typo_warns_without_disabling_the_other_route(self):
        self.config["strong"]["reasoning_effort"] = "hgih"
        self.replies["lookup"] = 200, answer("light")
        status = self.command("status")
        self.assertFalse(self.calls)
        for view in (
            status,
            self.probe((200, answer("light"))),
            self.command("preview lookup"),
        ):
            self.assertIn("strong.reasoning_effort", view)
            self.assertNotIn("hgih", view)
            self.assertIn("light -> small", view)
        self.assertEqual(len(self.calls), 2)
        self.assertNotIn("Next: /vsr preview", self.probe((200, answer("strong"))))
        self.config["light"]["reasoning_effort"] = "private"
        problem = self.command("preview lookup")
        self.assertIn("light.reasoning_effort", problem)
        self.assertNotIn("private", problem)
        del self.config["light"]["reasoning_effort"]
        for effort in (
            "minimal",
            "low",
            "medium",
            "HIGH",
            "none",
            "xhigh",
            "ultra",
            "max",
            "persistent",
            "disabled",
            "false",
        ):
            self.config["strong"]["reasoning_effort"] = effort
            self.assertNotIn("strong.reasoning_effort", self.command("status"))

    def test_doctor_distinguishes_policy_fallback_from_decision_failure(self):
        low = self.probe((200, answer("light", 0.6)))
        self.assertIn("Decision: OK", low)
        self.assertIn("low confidence", low)
        self.assertIn("strong -> large", low)
        for reply, reason in (
            ((401, b"private"), "HTTP 401"),
            ((503, b"private"), "HTTP 503"),
            ((200, b"private"), "invalid answer"),
        ):
            problem = self.probe(reply)
            self.assertIn("Decision: failed", problem)
            self.assertIn(reason, problem)
            self.assertIn("/health", problem)
            self.assertIn("Generation: not observed", problem)
            self.assertNotIn("credentials", problem)
            self.assertNotIn("Next: /vsr preview", problem)
            self.assertNotIn("private", problem)
        with patch("http.client.HTTPConnection.connect", side_effect=TimeoutError):
            self.assertIn("timeout", self.command("doctor"))

    def test_doctor_reports_only_observed_attempts_for_this_chat(self):
        def fail(session, start, code):
            self.host.fire_hook(
                model.request.failed,
                {
                    "session_id": session,
                    "turn_id": "private-turn",
                    "model": "private-model",
                    "provider": "private-provider",
                    "started_at": start,
                    "ended_at": start + 1,
                    "api_duration": 1,
                    "api_call_count": 1,
                    "status_code": code,
                    "error": {"message": "private error"},
                },
            )

        def check():
            text = self.probe((200, answer("light")))
            self.assertNotIn("private", text)
            return text

        fail(self.parent + "-child", 42, 403)
        self.assertIn("Generation: not observed", check())
        for start, code in enumerate((401, 403), 1):
            fail(self.parent, start, code)
            problem = check()
            self.assertIn(f"Generation: HTTP {code}", problem)
            self.assertIn("credentials", problem)
            self.assertIn("hermes -p <profile> model", problem)
            self.assertNotIn("Next: /vsr preview", problem)
            self.assertIn("Decision: OK", problem)
        fail(self.parent, 3, 503)
        failed = check()
        self.assertIn("Generation: HTTP 503", failed)
        self.assertNotIn("credentials", failed)
        self.assertNotIn("Next: /vsr preview", failed)
        self.host.fire_hook(
            model.request.finished,
            {
                "session_id": self.parent,
                "turn_id": "private-turn",
                "provider": "private-provider",
                "model": "private-model",
                "api_call_count": 1,
                "started_at": 5,
                "ended_at": 6,
                "api_duration": 1,
                "message_count": 1,
                "assistant_message": {"content": "private"},
                "assistant_content_chars": 7,
                "assistant_tool_call_count": 0,
            },
        )
        fail(self.parent, 4, 401)
        self.assertIn("Generation: response observed", check())
        self.assertIn("No vSR delegation", self.command())

    def test_status_distinguishes_saved_backend_from_receipt_without_network(self):
        with patch("socket.getaddrinfo", side_effect=AssertionError("network access")):
            status = self.command("status")
            for item in (
                "Saved backend: vsr",
                "no vSR delegation",
                "judge",
                "light -> small",
                "strong -> large",
                "default: strong",
                "0.8",
            ):
                self.assertIn(item, status)
            self.assertNotIn(self.config["endpoint"], status)
            self.record_child()
            self.saved = "default"
            status = self.command("status")
            self.assertIn("Saved backend: default", status)
            self.assertIn("vSR delegation recorded", status)
            self.assertIn("new chat", status)
            self.assertNotIn("existing", status)
        self.assertFalse(self.calls)

    def test_preview_uses_only_the_goal_and_preserves_the_real_receipt(self):
        self.record_child()
        before = self.command()
        self.assertIn("existing", before)
        for goal, tier, target in (
            ("private  lookup", "light", "small"),
            ("解释并发重试的问题", "strong", "large"),
        ):
            self.replies[goal] = 200, answer(tier, 0.8)
            result = self.command("preview " + goal)
            self.assertIn("preview", result)
            self.assertIn(f"{tier} -> {target}", result)
            self.assertIn("0.8", result)
            self.assertNotIn("fallback", result.lower())
            self.assertNotIn(goal, result)
            self.assertEqual(self.command(), before)
        self.assertEqual(len(self.calls), 2)
        for path, body in self.calls:
            self.assertEqual(path, "/v1/decisions")
            self.assertEqual(set(body), {"state", "questions", "model"})
            self.assertEqual(body["model"], "judge")
        self.assertEqual([b["state"] for _, b in self.calls], list(self.replies))

    def test_preview_keeps_the_below_threshold_choice_separate_from_the_route(self):
        self.config["default"] = "light"
        self.replies["task"] = 200, answer("strong", 0.79999)
        result = self.command("preview task")
        self.assertIn("strong", result)
        self.assertIn("0.79999", result)
        self.assertIn("low confidence", result)
        self.assertIn("light -> small", result)
        self.assertIn("No vSR delegation", self.command())

    def test_preview_keeps_confidence_readable_without_crossing_the_threshold(self):
        self.replies["task"] = 200, answer("light", 0.9726970129210535)
        self.assertIn("confidence: 0.9727\n", self.command("preview task"))
        self.config["min_confidence"] = 0.80001
        self.replies["task"] = 200, answer("light", 0.80002)
        self.assertIn("confidence: 0.80002\n", self.command("preview task"))

    def test_preview_before_switching_backend_and_omitted_defaults(self):
        self.saved = "default"
        for key in ("decision_model", "min_confidence", "default"):
            del self.config[key]
        status = self.command("status")
        self.assertIn("runtime default", status)
        self.assertIn("default: strong", status)
        self.assertIn("0.5", status)
        self.assertIn("delegation.backend", status)
        self.replies["task"] = 200, answer("light", 0.5)
        preview = self.command("preview task")
        self.assertIn("light -> small", preview)
        self.assertIn("default", preview)
        self.assertNotIn("model", self.calls[0][1])

    def test_status_with_missing_routes_keeps_session_evidence_and_setup_hint(self):
        self.record_child()
        self.config = {}
        self.saved = "default"
        status = self.command("status")
        self.assertIn("Saved backend: default", status)
        self.assertIn("vSR delegation recorded", status)
        self.assertIn("light.model", status)
        self.assertIn("strong.model", status)
        self.assertIn("config.yaml", status)
        self.assertFalse(self.calls)

    def test_error_reading_config_never_echoes_the_exception(self):
        class ProfileParseError(Exception):
            pass

        def unreadable(name):
            raise ProfileParseError("private excerpt of config.yaml")

        self.backends.config = unreadable
        for args in ("status", "doctor", "preview private"):
            result = self.command(args)
            self.assertIn("config", result)
            self.assertNotIn("private", result)
        self.assertFalse(self.calls)

    def test_saved_variables_are_not_presented_as_resolved_routes_or_sent(self):
        self.replies["task"] = 200, answer("light")
        for block, field in (
            (self.config, "decision_model"),
            (self.config["light"], "model"),
        ):
            with (
                self.subTest(field=field),
                patch.dict(block, {field: "${PRIVATE_SETTING}"}),
            ):
                for args in ("status", "doctor", "preview task"):
                    result = self.command(args)
                    self.assertIn("literal", result)
                    self.assertNotIn("PRIVATE_SETTING", result)
        self.assertFalse(self.calls)

    def test_preview_reports_safe_fallback_reasons(self):
        for reply, reason in (
            ((503, b"private"), "HTTP 503"),
            ((200, b"private"), "invalid answer"),
            ((200, answer("light", input_coverage="partial")), "invalid answer"),
            ((200, answer("light", error="deadline_exceeded")), "decision deadline"),
        ):
            with self.subTest(reason=reason):
                self.replies["private"] = reply
                result = self.command("preview private")
                self.assertIn("strong -> large", result)
                self.assertIn(reason, result)
                self.assertNotIn("private", result)
                self.assertNotIn("light", result)
        with patch(
            "http.client.HTTPConnection.connect", side_effect=ConnectionRefusedError
        ):
            result = self.command("preview private")
            self.assertIn("unavailable", result)
            self.assertIn("strong -> large", result)
            self.assertIn("runtime", result)

    def test_invalid_settings_do_not_send_the_goal_or_disclose_values(self):
        for settings, field in (
            ({}, "light"),
            (
                dict(self.config, endpoint="http://private@localhost/v1/decisions"),
                "endpoint",
            ),
            (
                dict(self.config, strong={"model": "private", "token": "private"}),
                "strong",
            ),
            (dict(self.config, min_confidence=True), "min_confidence"),
        ):
            self.config = settings
            for args in ("status", "doctor", "preview private"):
                with self.subTest(field=field, args=args):
                    result = self.command(args)
                    self.assertIn(field, result)
                    self.assertIn("delegation.backends.vsr", result)
                    self.assertNotIn("private", result)
        self.assertFalse(self.calls)


class HermesHooksTest(unittest.TestCase):
    def setUp(self):
        self.parent = self._testMethodName
        self.backend = "vsr"
        backends = SimpleNamespace(selected=lambda family: self.backend)
        services = FakeServices(session_id=self.parent, backends=backends)
        self.host = self.enterContext(TestHost(plugin, services=services))

    def view(self):
        return self.host.run_command("vsr", "")

    def test_compact_report_keeps_outcomes_and_does_not_infer_a_model(self):
        self.finish(
            {
                "results": [
                    {
                        "task_index": 0,
                        "status": "completed",
                        "exit_reason": "completed",
                        "route": {
                            "backend": "vsr",
                            "model": "small",
                            "label": "light -> small",
                            "reasoning_effort": "medium",
                        },
                    },
                    {
                        "task_index": 1,
                        "status": "completed",
                        "exit_reason": "max_iterations",
                        "route": {
                            "backend": "vsr",
                            "model": "large",
                            "label": "strong -> large",
                        },
                    },
                    {
                        "task_index": 2,
                        "route": {"backend": "vsr", "label": "light -> small"},
                    },
                ]
            }
        )
        view = self.view()
        self.assertIn("#0 completed | light -> small (medium)", view)
        self.assertIn("#1 incomplete | strong -> large", view)
        self.assertIn("iteration limit reached", view)
        self.assertIn("1/3 completed", view)
        self.assertIn("#2 completion unknown | light -> small | Hermes unknown", view)
        self.assertNotIn("Hermes small", view)
        self.assertNotIn("skills unknown", view)
        self.assertIn("/vsr details", view)
        details = self.host.run_command("vsr", "details")
        self.assertIn("Hermes small (medium)", details)
        self.assertIn("iteration limit reached", details)
        self.assertEqual(details.count("skills unknown"), 3)
        self.assertEqual(self.view(), view)

    def finish(self, payload, action="spawn"):
        self.host.fire_hook(
            tool.finished,
            {
                "tool_name": "delegate_task",
                "session_id": self.parent,
                "args": {"action": action},
                "result": json.dumps(payload),
            },
        )

    def start(self):
        self.host.fire_hook(
            subagent.started,
            {
                "parent_session_id": self.parent,
                "child_session_id": self.parent + "-child",
                "child_subagent_id": "a",
                "child_goal": "private goal",
            },
        )

    def stop(self, status=None):
        self.host.fire_hook(
            subagent.stopped,
            {
                "parent_session_id": self.parent,
                "child_session_id": self.parent + "-child",
                "child_status": status,
                "child_summary": "private child result",
                "tool_call_history": [],
                "duration_ms": 12,
            },
        )

    def end(self, completed, turn_id="private-turn"):
        self.host.fire_hook(
            turn.end,
            {
                "session_id": self.parent + "-child",
                "task_id": "a",
                "turn_id": turn_id,
                "completed": completed,
                "interrupted": False,
                "failed": False,
                "turn_exit_reason": (
                    "text_response(private)" if completed else "unknown"
                ),
            },
        )

    def test_stopped_is_not_a_completion_signal(self):
        self.start()
        self.finish({"status": "dispatched", "subagent_ids": ["a"]})
        self.stop("completed")
        self.assertIn("[stopped] completion unknown | observed unknown", self.view())
        self.end(False)
        self.assertIn("[stopped] incomplete | observed unknown", self.view())
        self.assertNotIn("private", self.view())

    def test_completed_child_before_dispatch_receipt(self):
        self.start()
        self.end(True)
        self.stop("completed")
        self.finish({"status": "dispatched", "subagent_ids": ["a"]})
        self.assertIn("[stopped] completed | observed unknown", self.view())
        self.assertNotIn("private", self.view())

    def test_foreground_fallback_and_skill_events(self):
        self.start()
        self.host.fire_hook(
            skill.lifecycle,
            {
                "action": "loaded",
                "skill_name": "private name",
                "provenance": None,
                "reused": True,
                "reuse_after_patch": True,
                "session_id": self.parent + "-child",
                "task_id": "a",
            },
        )
        self.stop()
        self.finish(
            {
                "results": [
                    {
                        "task_index": 0,
                        "subagent_id": "a",
                        "status": "completed",
                        "exit_reason": "max_iterations",
                        "truncated": True,
                        "route": {
                            "backend": "vsr",
                            "model": "backup",
                            "label": "strong -> primary",
                            "fallback_activated": True,
                        },
                    }
                ]
            }
        )
        summary = self.view()
        self.assertIn("strong -> primary | Hermes backup [Hermes fallback]", summary)
        self.assertIn("#0 incomplete", summary)
        details = self.host.run_command("vsr", "details")
        self.assertIn("loads=1 reused=1 after_edit=1", details)
        self.assertTrue(details.endswith("| incomplete"))
        self.assertNotIn("private", summary)

    def respond(self, turn_id, started_at, response_model):
        self.host.fire_hook(
            model.request.finished,
            {
                "session_id": self.parent + "-child",
                "task_id": "a",
                "turn_id": turn_id,
                "provider": "custom",
                "model": "alias",
                "response_model": response_model,
                "api_call_count": 1,
                "started_at": started_at,
                "ended_at": started_at + 1,
                "api_duration": 1,
                "message_count": 1,
                "assistant_message": {"role": "assistant", "content": ""},
                "assistant_content_chars": 0,
                "assistant_tool_call_count": 0,
            },
        )

    def test_delayed_model_event_does_not_replace_a_newer_turn(self):
        self.start()
        self.finish({"status": "dispatched", "subagent_ids": ["a"]})
        self.end(True, "first")
        self.respond("retry", 3, "backup")
        self.respond("first", 1, "original")
        self.end(False, "retry")
        self.stop("completed")
        self.assertIn("[stopped] incomplete | observed backup", self.view())
        self.assertIn(
            "observed backup | skills unknown | incomplete",
            self.host.run_command("vsr", "details"),
        )

    def test_timed_out_child_cannot_look_completed_even_with_a_late_answer(self):
        self.start()
        self.finish({"status": "dispatched", "subagent_ids": ["a"]})
        self.stop("timeout")
        self.end(True)
        self.assertIn("[stopped] incomplete | observed unknown", self.view())

    def test_control_actions_preserve_the_background_batch(self):
        self.finish({"status": "dispatched", "subagent_ids": ["a"]})
        self.start()
        self.respond("private-turn", 1, "served")
        for action in ("list", "steer", "stop", "continue"):
            self.finish({"status": "ok"}, action)
            self.assertIn("observed served", self.view())
            self.assertIn("intent and fallback unknown", self.view())

    def test_other_backend_never_claims_a_background_receipt(self):
        self.backend = "default"
        self.start()
        self.finish({"status": "dispatched", "subagent_ids": ["a"]})
        self.assertIn("No vSR delegation", self.view())

    def test_partial_refusal_survives_background_continuation(self):
        self.start()
        self.finish(
            {
                "status": "dispatched",
                "subagent_ids": ["a"],
                "refused": [
                    {
                        "task_index": 0,
                        "route": {"backend": "vsr", "refused": True},
                        "error": "private error",
                    }
                ],
            }
        )
        self.stop()
        self.assertIn("a [stopped]", self.view())
        self.start()
        self.finish({"status": "dispatched", "subagent_ids": ["a"]}, "continue")
        self.assertIn("a [active]", self.view())
        self.assertIn("#0 refused", self.view())
        self.assertNotIn("private", self.view())

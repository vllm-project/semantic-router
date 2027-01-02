"""Exercise the plugin across a loopback HTTP boundary, without Hermes."""

import json
import sys
import threading
import unittest
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vsr_routing import decide, route


def answer(choice, confidence=0.9, **extra):
    return {
        "answers": {
            "difficulty": {
                "type": "choice",
                "choice": choice,
                "confidence": confidence,
                "input_coverage": "complete",
                **extra,
            }
        }
    }


class Decisions(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, data))
        status, body = self.server.replies[data["state"]]
        if isinstance(body, threading.Event):
            body.wait(2)
            return
        self.send_response(status)
        if status == HTTPStatus.TEMPORARY_REDIRECT:
            self.send_header("Location", "/forbidden")
        self.end_headers()
        self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())


class DecisionCase(unittest.TestCase):
    def setUp(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Decisions)
        self.calls = server.calls = []
        self.replies = server.replies = {}
        thread = threading.Thread(
            target=server.serve_forever, args=(0.01,), daemon=True
        )
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.config = {
            "endpoint": f"http://127.0.0.1:{server.server_port}/v1/decisions",
            "decision_model": "judge",
            "min_confidence": 0.8,
            "default": "strong",
            "light": {"model": "small", "provider": "local", "reasoning_effort": "low"},
            "strong": {"model": "large", "reasoning_effort": "high"},
        }


class RoutingTest(DecisionCase):
    def test_siblings_use_their_own_goals_only(self):
        self.replies.update(
            lookup=(200, answer("light")), debug=(200, answer("strong"))
        )
        for index, goal in enumerate(("lookup", "debug", "debug", "lookup")):
            task = {
                "goal": goal,
                "context": "private",
                "index": index,
                "model": "other",
            }
            result = route(task, self.config)
            expected = self.config["light" if goal == "lookup" else "strong"]
            self.assertIn(expected["model"], result.pop("label"))
            self.assertEqual(result, expected)
            self.assertNotIn("label", expected)
            path, body = self.calls[index]
            self.assertEqual(path, "/v1/decisions")
            self.assertEqual(set(body), {"model", "questions", "state"})
            self.assertEqual(body["state"], goal)
            self.assertEqual(body["model"], "judge")
            question = body["questions"]["difficulty"]
            self.assertEqual(question["type"], "choice")
            self.assertEqual(set(question["criteria"]), {"light", "strong"})
            self.assertIs(question["require_full_input"], True)
            self.assertNotIn("private", json.dumps(body))

    def test_confidence_boundary_and_configured_default(self):
        self.config["default"] = "light"
        del self.config["decision_model"]
        self.replies["task"] = 200, answer("strong", 0.8)
        self.assertEqual(route({"goal": "task"}, self.config)["model"], "large")
        self.assertNotIn("model", self.calls[0][1])
        self.replies["task"] = 200, answer("strong", 0.799)
        result = route({"goal": "task"}, self.config)
        self.assertEqual(result["model"], "small")
        self.assertIn("low confidence", result["label"])
        self.assertIn("default", result["label"])

    def test_decision_keeps_raw_choice_for_preview_without_changing_child_fields(self):
        self.replies["task"] = 200, answer("light", 0.79)
        decision = decide("task", self.config)
        self.assertEqual((decision.choice, decision.confidence), ("light", 0.79))
        self.assertEqual(decision.tier, "strong")
        self.assertEqual(decision.reason, "low confidence")
        self.assertEqual(
            route({"goal": "task"}, self.config),
            {
                "model": "large",
                "reasoning_effort": "high",
                "label": "strong -> large (default, low confidence)",
            },
        )
        self.assertEqual(self.calls[0], self.calls[1])

    def test_unknown_or_incomplete_decisions_use_default(self):
        cases = [
            (503, b"private"),
            (307, answer("light")),
            (200, b"{"),
            (200, []),
            (200, {"answers": {}}),
            (200, answer("other")),
            (200, answer(["light"])),
            (200, answer("light", error="question_tokens")),
            (200, answer("light", type="score")),
            (200, answer("light", input_coverage=None)),
            (200, b" " * 65536 + json.dumps(answer("light")).encode()),
            *(
                (200, answer("light", c))
                for c in (None, True, "1", -1, 1.1, float("nan"))
            ),
        ]
        for i, reply in enumerate(cases):
            with self.subTest(reply=i):
                self.replies["private"] = reply
                result = route({"goal": "private"}, self.config)
                self.assertEqual(result["model"], "large")
                self.assertIn("default", result["label"])
                self.assertNotIn("private", str(result))
        self.assertEqual(len(self.calls), len(cases))

    def test_timeout_only_affects_one_task(self):
        release = threading.Event()
        self.addCleanup(release.set)
        self.replies.update(slow=(200, release), quick=(200, answer("light")))
        slow = route({"goal": "slow"}, dict(self.config, timeout_seconds=0.1))
        self.assertEqual(slow["model"], "large")
        self.assertIn("timeout", slow["label"])
        self.assertEqual(route({"goal": "quick"}, self.config)["model"], "small")

    def test_question_deadline_is_distinct_from_a_malformed_answer(self):
        self.replies["late"] = 200, {
            "answers": {"difficulty": {"type": "choice", "error": "deadline_exceeded"}}
        }
        result = route({"goal": "late"}, self.config)
        self.assertEqual(result["model"], "large")
        self.assertIn("default, decision deadline", result["label"])

    @patch(
        "http.client.HTTPConnection.connect",
        autospec=True,
        side_effect=ConnectionRefusedError,
    )
    def test_ipv6_loopback_uses_the_scheme_port_if_omitted(self, connect):
        settings = {**self.config, "endpoint": "http://[::1]/v1/decisions"}
        result = route({"goal": "lookup"}, settings)
        client = connect.call_args.args[0]
        self.assertEqual((client.host, client.port), ("::1", 80))
        self.assertIn("default, unavailable", result["label"])

    def test_missing_goal_never_sends_context(self):
        for goal in (None, "", "   "):
            result = route({"goal": goal, "context": "private"}, self.config)
            self.assertEqual(result["model"], "large")
            self.assertIn("missing goal", result["label"])
        self.assertFalse(self.calls)

    @patch("vsr_routing._ask", side_effect=AssertionError("unexpected decision"))
    def test_bad_configuration_refused_before_dispatch(self, ask):
        for change in (
            {"default": "other"},
            {"light": {}},
            {"strong": {"model": " "}},
            {"light": {"model": "a", "api_key": "private"}},
            {"min_confidence": True},
            {"min_confidence": 1.01},
            {"timeout_seconds": 0},
            {"timeout_seconds": float("inf")},
            {"endpoint": "http://private@localhost/v1/decisions"},
            {"endpoint": "file:///v1/decisions"},
            {"endpoint": "http://example.org/v1/decisions"},
            {"endpoint": "http://localhost/v1/decisions?key=private"},
            {"endpoint": "http://localhost:0/v1/decisions"},
            {"endpoint": "http://localhost/v1/chat/completions"},
            {"endpoint": "http://localhost/\nprivate/v1/decisions"},
            {"endpoint": "http://localhost:99999/v1/decisions"},
            {"light": {"model": "one\nprivate"}},
            {"decision_model": 1},
            {"timeout": "private"},
        ):
            with self.subTest(change=change):
                with self.assertRaises(ValueError) as exc:
                    route({"goal": "lookup"}, {**self.config, **change})
                self.assertNotIn("private", str(exc.exception))
        ask.assert_not_called()

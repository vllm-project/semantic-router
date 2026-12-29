"""Opt-in event contract checks with the pinned Hermes SDK's in-process host."""

import json
import unittest
from types import SimpleNamespace

from hermes_sdk import model, skill, subagent, tool
from hermes_sdk.testing import FakeServices, TestHost

from .. import plugin


class HermesHooksTest(unittest.TestCase):
    def setUp(self):
        self.parent = self._testMethodName
        self.backend = "vsr"
        backends = SimpleNamespace(selected=lambda family: self.backend)
        services = FakeServices(session_id=self.parent, backends=backends)
        self.host = self.enterContext(TestHost(plugin, services=services))

    def view(self):
        return self.host.run_command("vsr", "")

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

    def stop(self):
        self.host.fire_hook(
            subagent.stopped,
            {
                "parent_session_id": self.parent,
                "child_session_id": self.parent + "-child",
                "tool_call_history": [],
                "duration_ms": 12,
            },
        )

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
        self.assertIn("loads=1 reused=1 after_edit=1", summary)
        self.assertNotIn("private", summary)

    def test_control_actions_preserve_the_background_batch(self):
        self.finish({"status": "dispatched", "subagent_ids": ["a"]})
        self.start()
        self.host.fire_hook(
            model.request.finished,
            {
                "session_id": self.parent + "-child",
                "task_id": "a",
                "provider": "custom",
                "model": "alias",
                "response_model": "served",
                "api_call_count": 1,
                "started_at": 1,
                "ended_at": 2,
                "api_duration": 1,
                "message_count": 1,
                "assistant_message": {"role": "assistant", "content": ""},
                "assistant_content_chars": 0,
                "assistant_tool_call_count": 0,
            },
        )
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

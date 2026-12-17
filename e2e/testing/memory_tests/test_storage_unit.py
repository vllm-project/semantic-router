"""Offline regressions for the conversation storage and retrieval assertions."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

from memory_tests import base, test_storage


class MemoryStorageAssertionsTest(unittest.TestCase):
    def _run_storage_case(self, *, store_conversation: bool, inject_conversation: bool):
        conversation = ""
        stored_contents = ["I like tea."]
        store = Mock()
        store.is_available.return_value = True
        store.count_memories.side_effect = lambda _user: len(stored_contents)

        def search_memories(_user, keyword):
            return [
                {"content": content}
                for content in stored_contents
                if keyword.lower() in content.lower()
            ]

        def respond(_url, *, json, **_kwargs):
            nonlocal conversation
            output = json["input"]
            if json["auto_store"]:
                conversation = output
                if store_conversation:
                    stored_contents.append(conversation)
            else:
                self.assertNotIn("previous_response_id", json)
                if inject_conversation:
                    output = f"{conversation}\n{output}"
            return SimpleNamespace(
                status_code=200,
                headers={},
                json=lambda: {"status": "completed", "output_text": output},
            )

        store.search_memories.side_effect = search_memories
        with (
            patch.dict(base.os.environ, {"CI_REQUIRE_MEMORY_TESTS": "1"}),
            patch.object(base, "MilvusVerifier", return_value=store),
            patch.object(base.requests, "post", side_effect=respond),
            patch.object(base.time, "sleep"),
            redirect_stdout(StringIO()),
        ):
            result = unittest.TestResult()
            test_storage.MemoryStorageTest("test_01_store_turns_from_conversation").run(
                result
            )
        return result

    def test_accepts_stored_fact_retrieved_in_a_new_session(self):
        result = self._run_storage_case(
            store_conversation=True, inject_conversation=True
        )

        self.assertTrue(result.wasSuccessful(), result.failures + result.errors)
        self.assertEqual(result.skipped, [])

    def test_rejects_echoed_question_when_retrieval_is_disabled(self):
        result = self._run_storage_case(
            store_conversation=True, inject_conversation=False
        )

        self.assertEqual(len(result.failures), 1)
        self.assertIn("New session did not retrieve", result.failures[0][1])

    def test_rejects_unrelated_milvus_records(self):
        result = self._run_storage_case(
            store_conversation=False, inject_conversation=True
        )

        self.assertEqual(len(result.failures), 1)
        self.assertIn("No stored memory contains", result.failures[0][1])

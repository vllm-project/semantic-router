"""Offline tests for the Milvus memory search helper."""

import unittest
from unittest.mock import Mock, patch

from memory_tests import base


class MilvusVerifierTest(unittest.TestCase):
    def setUp(self):
        with patch.object(base, "MILVUS_AVAILABLE", False):
            self.verifier = base.MilvusVerifier()
        self.verifier.client = Mock()
        self.verifier.flush = Mock(return_value=True)

    def test_retries_until_keyword_matches(self):
        unrelated = {"id": "old", "content": "I like tea"}
        target = {"id": "new", "content": "My project is cedar-72"}
        self.verifier.client.query.side_effect = [[unrelated], [unrelated, target]]

        with patch.object(base.time, "sleep"):
            matches = self.verifier.search_memories(
                "example-user", "cedar-72", max_retries=3
            )

        self.assertEqual(matches, [target])
        self.assertEqual(self.verifier.client.query.call_count, 2)

    def test_returns_empty_after_exhausting_attempts(self):
        self.verifier.client.query.return_value = [
            {"id": "old", "content": "I like tea"}
        ]

        with patch.object(base.time, "sleep"):
            matches = self.verifier.search_memories(
                "example-user", "cedar-72", max_retries=3
            )

        self.assertEqual(matches, [])
        self.assertEqual(self.verifier.client.query.call_count, 3)

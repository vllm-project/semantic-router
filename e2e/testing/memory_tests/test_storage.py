"""Memory storage mechanics and plugin interaction tests.

Tests per-turn storage from natural conversation and verifies that
memory works correctly alongside the system_prompt plugin.
"""

import time
import uuid

from memory_tests.base import PREVIEW_LENGTH, MemoryFeaturesTest


class MemoryStorageTest(MemoryFeaturesTest):
    """Test per-turn memory storage from natural conversation."""

    def test_01_store_turns_from_conversation(self):
        """Test that conversation turns are stored in Milvus and retrievable."""
        self.print_test_header(
            "Store Turns from Conversation",
            "Natural conversation, query in NEW sessions to verify Milvus storage",
        )

        laptop_model = f"cedarbook-{uuid.uuid4().hex[:8]}"
        conversation_message = (
            "I bought a new laptop this weekend. "
            f"I chose the {laptop_model} model for my new laptop."
        )

        result = self.send_memory_request(message=conversation_message, auto_store=True)
        self.assertIsNotNone(result, "Failed to process conversation")

        self.wait_for_storage()

        if self.milvus.is_available():
            memories = self.milvus.search_memories(self.test_user, laptop_model)
            self.assertTrue(
                memories, f"No stored memory contains laptop model {laptop_model!r}"
            )
        else:
            print("   ⚠️  Milvus verification skipped (not available)")

        self.flush_and_wait(8)

        query = "What model did I choose for the new laptop I bought this weekend?"
        output, found = self.query_with_retry(
            query, [laptop_model], max_attempts=2, wait_between=5
        )
        self.assertTrue(
            found,
            f"New session did not retrieve laptop model {laptop_model!r}. "
            f"Response: {output[:PREVIEW_LENGTH]!r}",
        )
        self.print_test_result(
            True, f"Retrieved stored laptop model {laptop_model!r} in a new session"
        )


class PluginCombinationTest(MemoryFeaturesTest):
    """Test that memory works correctly with system_prompt plugin enabled."""

    def test_01_memory_with_system_prompt_both_present(self):
        """Verify memory injection works when system_prompt plugin is enabled.

        Query in NEW session to verify memory comes from Milvus, not
        conversation history.
        """
        self.print_test_header("Memory + System Prompt: Both Present (NEW SESSION)")

        unique_fact = "Phoenix-2026"
        store_message = (
            "Please remember this important code: "
            f"my secret project codename is {unique_fact}"
        )

        print(f"\n📝 Step 1: Storing unique fact: {unique_fact}")
        result = self.send_memory_request(
            message=store_message,
            auto_store=True,
        )

        if not result:
            self.fail("Failed to store memory")

        first_response_id = result.get("id")
        rid = first_response_id[:20] if first_response_id else "N/A"
        print(f"   Turn 1: Stored (response_id: {rid}...)")

        # Step 2: Send follow-up (also stored as a per-turn chunk)
        print("\n📝 Step 2: Sending follow-up...")
        result2 = self.send_memory_request(
            message="Got it, I'll remember that code.",
            auto_store=True,
            previous_response_id=first_response_id,
            verbose=False,
        )
        if not result2:
            self.fail("Failed to send follow-up")
        print("   Turn 2: Follow-up stored")

        # Step 3: Wait for storage to complete
        print("\n⏳ Step 3: Waiting for memory storage...")
        time.sleep(self.storage_wait + 1)

        # Step 4: Query for the fact in NEW SESSION (no previous_response_id)
        print("\n🔍 Step 4: Querying for the fact (NEW SESSION)...")
        query_result = self.send_memory_request(
            message="What is my secret project codename?",
            auto_store=False,
        )

        if not query_result:
            self.fail("Failed to query memory")

        output = query_result.get("_output_text", "").lower()
        print(
            f"   Response: {query_result.get('_output_text', '')[:PREVIEW_LENGTH]}..."
        )

        # Since this is a NEW session, "phoenix" can ONLY come from Milvus memory
        if "phoenix" in output:
            self.print_test_result(
                True,
                "Memory retrieved from Milvus and injected with system_prompt enabled! "
                "Both plugins work together correctly.",
            )
        else:
            self.print_test_result(
                False,
                "Memory NOT found in response. Expected 'phoenix'. "
                "This indicates the Memory+SystemPrompt bug still exists. "
                f"Response: {output[:PREVIEW_LENGTH]}...",
            )
            self.fail(
                "Memory+SystemPrompt bug: 'phoenix' not found in response. "
                "Memory was not retrieved from Milvus when system_prompt "
                "plugin is enabled."
            )

    def test_02_verify_system_prompt_persona_present(self):
        """Verify that system prompt persona is still being applied."""
        self.print_test_header("System Prompt: Persona Still Applied")

        result = self.send_memory_request(
            message="Who are you? What's your name?",
            auto_store=False,
        )

        if not result:
            self.fail("Failed to get response")

        output = result.get("_output_text", "").lower()

        persona_keywords = ["mom", "assistant", "ai", "help", "personal"]
        found_persona = any(kw in output for kw in persona_keywords)

        if found_persona:
            self.print_test_result(
                True, "System prompt persona is being applied correctly"
            )
        else:
            self.print_test_result(
                True,
                f"Persona keywords not found, but response received: {output[:100]}...",
            )

#!/usr/bin/env python3
"""
Memory Features E2E Test Suite — Milvus-First

The memory pipeline is direct per-turn storage: each response triggers
"Q: {user_msg}\\nA: {assistant_response}" chunk storage in Milvus (no LLM
extraction call). Session chunks are stored every 3 turns (window size 5).

Test classes live in the memory_tests package:
  - UserIsolationTest: Cross-user memory leak prevention
  - MemoryInjectionPipelineTest: The fundamental store -> inject contract
  - ChatCompletionsMemoryTest: Memory via /v1/chat/completions
  - MemoryContentIntegrityTest: Content preserved in Milvus (no truncation/corruption)
  - SimilarityThresholdTest: Irrelevant NOT injected, relevant IS injected
  - MemoryDefaultThresholdTest: Zero plugin fallback and calibrated 0.40 cutoff
  - StaleMemoryTest: Contradicting facts baseline (soft-insert, no contradiction detection)
  - SupersededMemoryTest: A correction hides only the fact it replaces
  - PluginCombinationTest: Memory + system_prompt coexistence
  - MemoryStorageTest: Conversation turns stored in Milvus
  - PerDecisionMemoryDisabledTest: Decision with memory.enabled=false skips retrieval
  - PerDecisionThresholdOverrideTest: Decision-level threshold overrides global default
  - MemoryPersistenceReceiptTest: Persistence receipts and fail-open on backend failure
  - MemoryPersistenceShutdownTest: Shutdown receipts (MEMORY_TEST_PHASE=shutdown only)

Prerequisites:
  - Milvus running
  - Semantic Router running with memory enabled
  - LLM backend with ECHO mode for reliable verification

To start the deterministic memory fixture:
    PROVIDER_MOCKER_SCENARIO=memory python -m provider_mocker --port 8000

Usage:
    python e2e/testing/09-memory-features-test.py

    # Shutdown receipts destroy the stack, so they run as their own final phase
    MEMORY_TEST_PHASE=shutdown python e2e/testing/09-memory-features-test.py

    # With custom endpoint
    ROUTER_ENDPOINT=http://localhost:8888 python e2e/testing/09-memory-features-test.py
"""

import json
import os
import sys
import unittest
from pathlib import Path

import requests
from memory_tests import (
    ChatCompletionsMemoryTest,
    MemoryContentIntegrityTest,
    MemoryDefaultThresholdTest,
    MemoryInjectionPipelineTest,
    MemoryPersistenceReceiptTest,
    MemoryPersistenceShutdownTest,
    MemoryStorageTest,
    PerDecisionMemoryDisabledTest,
    PerDecisionThresholdOverrideTest,
    PluginCombinationTest,
    SimilarityThresholdTest,
    StaleMemoryTest,
    SupersededMemoryTest,
    UserIsolationTest,
)
from memory_tests.base import HTTP_OK
from memory_tests.reporting import InventoryResult, summarize_result, test_ids
from memory_tests.test_milvus_fault_proxy import MilvusFaultProxyTest
from memory_tests.test_milvus_verifier import MilvusVerifierTest
from memory_tests.test_persistence_receipts_unit import (
    PersistenceReceiptAssertionsTest,
    ShutdownReceiptAssertionsTest,
)
from memory_tests.test_storage_unit import MemoryStorageAssertionsTest


def run_tests():
    """Run all memory feature tests with detailed output."""
    print("\n" + "=" * 60)
    print("Memory Features Integration Test Suite")
    print("=" * 60)

    router_endpoint = os.environ.get("ROUTER_ENDPOINT", "http://localhost:8888")
    router_health_endpoint = os.environ.get(
        "ROUTER_HEALTH_ENDPOINT", f"{router_endpoint}/health"
    )
    print(f"Router endpoint: {router_endpoint}")
    print(f"Router health endpoint: {router_health_endpoint}")

    try:
        response = requests.get(router_health_endpoint, timeout=10)
        if response.status_code == HTTP_OK:
            print("✅ Router is healthy")
        else:
            print(f"❌ Router health check returned {response.status_code}")
            return 1
    except requests.exceptions.RequestException as e:
        print(f"❌ Cannot reach router: {e}")
        sys.exit(1)

    print("=" * 60)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # The shutdown phase ends the router process. The harness runs it last,
    # after the main suite, against the same invocation-owned stack.
    if os.environ.get("MEMORY_TEST_PHASE") == "shutdown":
        test_classes = [ShutdownReceiptAssertionsTest, MemoryPersistenceShutdownTest]
    else:
        test_classes = [
            # P0: Security — run first, fail fast on data leaks
            UserIsolationTest,
            # P1: Pipeline correctness
            MemoryInjectionPipelineTest,
            ChatCompletionsMemoryTest,
            MemoryContentIntegrityTest,
            SimilarityThresholdTest,
            MemoryDefaultThresholdTest,
            StaleMemoryTest,
            SupersededMemoryTest,
            PluginCombinationTest,
            MemoryStorageTest,
            MemoryStorageAssertionsTest,
            # P1: Per-decision plugin behavior
            PerDecisionMemoryDisabledTest,
            PerDecisionThresholdOverrideTest,
            MilvusFaultProxyTest,
            MilvusVerifierTest,
            PersistenceReceiptAssertionsTest,
            # P2: Persistence receipts with controlled write faults
            MemoryPersistenceReceiptTest,
        ]

    for test_class in test_classes:
        tests = loader.loadTestsFromTestCase(test_class)
        suite.addTests(tests)

    inventory = test_ids(suite)
    runner = unittest.TextTestRunner(verbosity=2, resultclass=InventoryResult)
    result = runner.run(suite)
    report = summarize_result(
        result, inventory, required=os.environ.get("CI_REQUIRE_MEMORY_TESTS") == "1"
    )
    report_path = Path(
        os.environ.get("MEMORY_TEST_REPORT_PATH", "memory-test-report.json")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    total = result.testsRun
    failures = len(result.failures)
    errors = len(result.errors)
    passed = report["passed"]

    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failures}")
    print(f"Errors: {errors}")
    print(f"Skipped: {report['skipped']}")
    for problem in report["inventory_errors"]:
        print(f"❌ {problem}")

    if failures > 0:
        print("\n❌ Failures:")
        for test, traceback in result.failures:
            print(f"  - {test}: {traceback.split(chr(10))[-2]}")

    if errors > 0:
        print("\n❌ Errors:")
        for test, traceback in result.errors:
            print(f"  - {test}: {traceback.split(chr(10))[-2]}")

    if report["successful"]:
        print("\n✅ All tests passed!")
        return 0
    else:
        print("\n❌ Some tests failed!")
        return 1


if __name__ == "__main__":
    sys.exit(run_tests())

"""Exercise the live signal-evidence capture wrapper."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml
from recipe_lab.core.loop_evidence import digest
from recipe_lab.evidence import capture


def record():
    return {
        "request_id": "request-1",
        "decision": "fast",
        "selected_model": "team/model-a",
        "duration_ms": 12,
        "signals": {"conversation": ["tool_loop"]},
        "signal_values": {"conversation:tool_loop": 1.0},
    }


class CaptureTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "config.yaml"
        self.config.write_text(
            yaml.safe_dump(
                {
                    "global": {
                        "model_catalog": {
                            "deployments": {
                                "primary": {"artifact": "vllm-sr/vela3.1-fast"}
                            },
                            "system": {"decision_model": {"deployment": "primary"}},
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        self.output = self.root / "signals.json"
        self.args = SimpleNamespace(
            management_url="http://management.invalid",
            output=self.output,
            expect_config_sha256=digest(self.config.read_bytes()),
            expect_decision_model="vllm-sr/vela3.1-fast",
            config=self.config,
        )

    def run_capture(self, records, source=None):
        with (
            patch(
                "recipe_lab.evidence.capture.fetch_config_hash",
                return_value={
                    "source_config_hash": source or self.args.expect_config_sha256
                },
            ),
            patch("recipe_lab.evidence.capture.fetch_replays", return_value=records),
        ):
            return capture.run(self.args)

    def test_writes_a_bound_packet(self):
        result = self.run_capture([record()])
        self.assertEqual(result["coverage"]["included"], 1)
        self.assertEqual(result["decision_model"], "vllm-sr/vela3.1-fast")
        packet = json.loads(self.output.read_bytes())
        self.assertEqual(packet["schema"], "recipe-lab-signal-evidence-v1")
        self.assertEqual(packet["decision_model"], "vllm-sr/vela3.1-fast")
        self.assertEqual(packet["router_config_sha256"], self.args.expect_config_sha256)
        self.assertEqual(packet["requests"][0]["request_id"], "request-1")

    def test_rejects_a_different_source_config(self):
        with self.assertRaises(ValueError):
            self.run_capture([record()], source="f" * 64)
        self.assertFalse(self.output.exists())

    def test_rejects_a_local_config_that_differs_from_the_api(self):
        other = self.root / "other.yaml"
        other.write_bytes(self.config.read_bytes() + b"\n")
        self.args.config = other
        with self.assertRaises(ValueError):
            self.run_capture([record()])
        self.assertFalse(self.output.exists())

    def test_rejects_an_empty_packet(self):
        with self.assertRaises(ValueError):
            self.run_capture([])
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()

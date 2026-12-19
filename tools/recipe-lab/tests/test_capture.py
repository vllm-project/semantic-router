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
            workspace=self.root,
            measurement=None,
            min_replay_coverage=0.95,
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

    def test_packet_must_cover_the_measurement(self):
        harness = self.root / "episode" / "requests.jsonl"
        harness.parent.mkdir(parents=True)
        harness.write_text(
            json.dumps(
                {
                    "request_id": "request-1",
                    "response_headers": {"x-vsr-replay-id": "rp-1"},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        measurement = {
            "config_sha256": self.args.expect_config_sha256,
            "cases": {"task": {}},
            "evidence": {str(harness): "sha"},
        }
        self.args.measurement = "rec-test"
        with patch("recipe_lab.loop.Ledger") as ledger:
            ledger.return_value.measure.return_value = measurement
            result = self.run_capture(
                [
                    dict(record(), id="rp-1"),
                    dict(record(), request_id="rp-1", id="rp-other"),
                ]
            )
            rows = json.loads(self.output.read_bytes())["requests"]
            self.assertEqual([row["request_id"] for row in rows], ["request-1"])
            self.assertEqual(result["measurement"], "rec-test")
            self.assertEqual(result["measurement_coverage"], 1.0)
            with self.assertRaises(ValueError):
                self.run_capture([dict(record(), id="rp-other")])
            with self.assertRaisesRegex(ValueError, "covers 0 of 1"):
                self.run_capture(
                    [
                        dict(record(), id="rp-1", lifecycle_state="failed"),
                        dict(record(), request_id="other", id="rp-other"),
                    ]
                )

    def test_measurement_binding_drops_records_from_another_run(self):
        self.args.measurement = "rec-1"
        self.args.workspace = self.root
        self.args.min_replay_coverage = 0.95
        other = {**record(), "request_id": "request-2"}
        with (
            patch("recipe_lab.loop.Ledger") as ledger_class,
            patch(
                "recipe_lab.search.exposure.request_scope",
                return_value={"request-1": "task"},
            ),
        ):
            ledger_class.return_value.measure.return_value = {
                "config_sha256": self.args.expect_config_sha256
            }
            result = self.run_capture([record(), other])
        packet = json.loads(self.output.read_bytes())
        self.assertEqual(
            [row["request_id"] for row in packet["requests"]], ["request-1"]
        )
        self.assertEqual(packet["coverage"]["excluded"]["outside_measurement"], 1)
        self.assertEqual(result["measurement"], "rec-1")
        self.assertEqual(result["measurement_coverage"], 1.0)

    def test_measurement_binding_rejects_missing_requests(self):
        self.args.measurement = "rec-1"
        self.args.workspace = self.root
        self.args.min_replay_coverage = 1.0
        with (
            patch("recipe_lab.loop.Ledger") as ledger_class,
            patch(
                "recipe_lab.search.exposure.request_scope",
                return_value={"request-1": "task", "request-2": "task"},
            ),
        ):
            ledger_class.return_value.measure.return_value = {
                "config_sha256": self.args.expect_config_sha256
            }
            with self.assertRaisesRegex(ValueError, "packet covers"):
                self.run_capture([record()])
        self.assertFalse(self.output.exists())

    def test_measurement_recorded_under_another_config_is_rejected(self):
        self.args.measurement = "rec-1"
        self.args.workspace = self.root
        with (
            patch("recipe_lab.loop.Ledger") as ledger_class,
            patch(
                "recipe_lab.search.exposure.request_scope",
                return_value={"request-1": "task"},
            ),
        ):
            ledger_class.return_value.measure.return_value = {"config_sha256": "f" * 64}
            with self.assertRaisesRegex(ValueError, "another config"):
                self.run_capture([record()])
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()

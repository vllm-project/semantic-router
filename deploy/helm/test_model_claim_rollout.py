"""Helm render assertions for the Router's model claim rollout strategy."""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"
EXCLUSIVE = "ReadWriteOncePod"


def router_spec(values: dict) -> dict:
    result = subprocess.run(
        [
            "helm",
            "template",
            "rollout",
            str(CHART),
            "--is-upgrade",
            "--show-only",
            "templates/deployment.yaml",
            "-f",
            "-",
        ],
        input=yaml.safe_dump(values),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise AssertionError(result.stderr)
    return yaml.safe_load(result.stdout)["spec"]


class ModelClaimRolloutTest(unittest.TestCase):
    def test_exclusive_model_claim_recreates_the_pod(self) -> None:
        for claim in ("", "external-models"):
            with self.subTest(existing_claim=claim):
                spec = router_spec(
                    {"persistence": {"accessMode": EXCLUSIVE, "existingClaim": claim}}
                )
                self.assertEqual(
                    spec.get("strategy"), {"type": "Recreate", "rollingUpdate": None}
                )
                if claim:
                    models_volume = next(
                        volume
                        for volume in spec["template"]["spec"]["volumes"]
                        if volume["name"] == "models-volume"
                    )
                    self.assertEqual(
                        models_volume["persistentVolumeClaim"]["claimName"], claim
                    )

    def test_other_model_storage_keeps_default_rollout(self) -> None:
        for values in (
            {},
            {"persistence": {"accessMode": "ReadWriteMany"}},
            {"persistence": {"existingClaim": "external-models"}},
            {"persistence": {"enabled": False, "accessMode": EXCLUSIVE}},
            {
                "persistence": {"accessMode": EXCLUSIVE},
                "extraVolumes": [{"name": "other-models", "emptyDir": {}}],
                "extraVolumeMounts": [
                    {"name": "other-models", "mountPath": "/app/models"}
                ],
            },
        ):
            with self.subTest(values=values):
                self.assertNotIn("strategy", router_spec(values))

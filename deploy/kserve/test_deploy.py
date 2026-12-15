"""Exercise the KServe deployment helper without a cluster."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

KSERVE_DIR = Path(__file__).resolve().parent
SINGLE = ("-i", "granite", "-m", "granite")
FAKE_OC = """#!/bin/sh
echo "$*" >> "$CALLS"
case "$1 $2" in
    "get namespace"|"get llminferenceservice"|"get pods"|"get svc")
        [ "$MISSING" != namespace ] && [ "$MISSING" != "$2" ] || exit 1 ;;
esac
case "$1 $2" in
    "get llminferenceservice") echo True ;;
    "get pods")
        case "$*" in
            *status.phase*) echo Running ;;
            *containerStatuses*) echo "true true" ;;
            *) echo predictor ;;
        esac ;;
    "get svc")
        case "$3" in
            model-b-*) echo 10.0.0.9 ;;
            *) echo 10.0.0.8 ;;
        esac ;;
    "get deployment") exit 1 ;;
    "apply -f") if [ "$3" = - ]; then cat >/dev/null; fi ;;
esac
"""


class DeployTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        for source in [KSERVE_DIR / "deploy.sh", *KSERVE_DIR.glob("*.yaml")]:
            shutil.copy(source, self.root)
        oc = self.root / "oc"
        oc.write_text(FAKE_OC, encoding="utf-8")
        oc.chmod(0o755)

    def deploy(self, *args, missing=""):
        calls = self.root / "calls"
        result = subprocess.run(
            ["bash", "deploy.sh", "-n", "demo", *args],
            cwd=self.root,
            env={
                "PATH": f"{self.root}:/usr/bin:/bin",
                "KUBECONFIG": os.devnull,
                "CALLS": str(calls),
                "MISSING": missing,
            },
            input="y\n",
            check=False,
            text=True,
            capture_output=True,
            timeout=15,
        )
        commands = calls.read_text(encoding="utf-8").splitlines()
        if "--dry-run" in args:
            writes = [c for c in commands if c.split()[0] not in ("get", "whoami")]
            self.assertEqual(writes, [])
            self.assertIn("--- deployment.yaml ---", result.stdout)
            if missing:
                self.assertIn("placeholder 10.0.0.1", result.stderr)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout, commands

    def test_simulator_previews_both_services(self):
        output, _ = self.deploy("--simulator", "--dry-run")
        for name, ip in [("model-a", "10.0.0.8"), ("model-b", "10.0.0.9")]:
            self.assertIn(f"--- service-predictor-stable-{name}.yaml ---", output)
            self.assertIn(f"'{ip}:8000'", output)

    def test_single_model_preview_with_inline_service(self):
        (self.root / "service-predictor-stable.yaml").unlink()
        output, _ = self.deploy(*SINGLE, "--dry-run")
        self.assertIn("name: granite-predictor-stable", output)
        self.assertIn("'10.0.0.8:8000'", output)

    def test_preview_with_missing_namespace(self):
        output, _ = self.deploy("--simulator", "--dry-run", missing="namespace")
        self.assertIn("'10.0.0.1:8000'", output)

    def test_preview_before_predictor_service_exists(self):
        output, commands = self.deploy(*SINGLE, "--dry-run", missing="svc")
        self.assertIn("get llminferenceservice granite -n demo", commands)
        self.assertIn('name: "granite-predictor-stable"', output)
        self.assertIn("'10.0.0.1:8000'", output)

    def test_preview_without_validation(self):
        output, _ = self.deploy(*SINGLE, "--dry-run", "--skip-validation")
        self.assertIn("'10.0.0.8:8000'", output)

    def test_deployment_still_applies_and_patches_the_predictor(self):
        _, commands = self.deploy(*SINGLE)
        self.assertTrue(
            any(
                "service-predictor-stable-granite" in c and c.startswith("apply ")
                for c in commands
            )
        )
        self.assertTrue(
            any(c.startswith("patch svc granite-predictor-stable ") for c in commands)
        )


if __name__ == "__main__":
    unittest.main()

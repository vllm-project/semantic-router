"""Exercise Recipe Preview logging without a router, container daemon or network."""

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


@unittest.skipUnless(
    os.name == "posix", "the Preview runner requires Bash and symlinks"
)
class RecipePreviewDiagnosticsTests(unittest.TestCase):
    def test_phase_logs_preserve_the_runner_outcome(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "e2e/testing/run_recipe_conformance.sh"
            runner.parent.mkdir(parents=True)
            runner.symlink_to(REPO_ROOT / "e2e/testing/run_recipe_conformance.sh")
            # Exercise the runner without starting a stack or contacting a router.
            for name, script in {
                "vllm-sr": '[ "$1" != serve ] || [ "$FAIL" != serve ]',
                "python3": """
                    case "$*" in
                      -) echo router ;;
                      *runtime-auth*) echo "TEST_TOKEN|ready" ;;
                      *" eval "*) [ "$FAIL" != probes ] ;;
                    esac""",
                "curl": 'test "$VSR_MGMT_TOKEN" = "$TEST_TOKEN"',
                "docker": "exit 0",
                "free": "echo memory-snapshot; exit 1",
            }.items():
                command = root / name
                command.write_text(f"#!/bin/sh\n{script}\n")
                command.chmod(0o755)

            ready = ["startup/started", "startup/ready", "probes/started"]
            for failure, expected in (
                ("serve", ["startup/started", "startup/serve-failed"]),
                ("ready", ["startup/started", "startup/readiness-failed"]),
                ("probes", [*ready, "probes/failed"]),
                ("", [*ready, "probes/passed"]),
            ):
                with self.subTest(failure=failure):
                    result = subprocess.run(
                        ["bash", str(runner)],
                        env={
                            "PATH": f"{root}:{os.defpath}",
                            "RECIPES": "fixture",
                            "ROUTER_IMAGE": "test-router",
                            "READY_TIMEOUT_SECONDS": "0" if failure == "ready" else "3",
                            "TEST_TOKEN": "never-print-this",
                            "FAIL": failure,
                        },
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    self.assertEqual(
                        result.returncode, 1 if failure else 0, result.stderr
                    )
                    phases = re.findall(
                        r"recipe=fixture phase=(\S+) status=(\S+) elapsed_s=\d+",
                        result.stderr,
                    )
                    self.assertEqual([f"{p}/{s}" for p, s in phases], expected)
                    self.assertEqual(
                        result.stderr.count("memory-snapshot"),
                        2 if failure in ("serve", "ready") else 3,
                    )
                    self.assertNotIn("never-print-this", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()

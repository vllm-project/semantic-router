"""Use a real pipeline so its final stage can mask a timeout."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

OBSERVER = (
    Path(__file__).parents[1]
    / "examples"
    / "agent-signal-ablation"
    / "observe_timeout.bash"
)


def _bash(command):
    if os.name != "posix" or not all(
        shutil.which(name) for name in ("bash", "timeout", "tail")
    ):
        pytest.skip("the optional shell observer requires Bash 5+ and GNU timeout")
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        env={"PATH": os.environ["PATH"], "BASH_ENV": str(OBSERVER)},
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )


def test_observe_masked_timeout_preserves_pipeline_exit_and_output():
    if _bash('test -n "$EPOCHREALTIME"').returncode:
        pytest.skip("Bash 5+ required")
    result = _bash("cd / && timeout 0.1s sleep 2 2>&1 | tail -1")
    assert result.returncode == 0
    assert result.stdout == ""
    assert re.fullmatch(
        r"\[tool execution: first_exit_code=124 exit_code=0 elapsed_ms=\d+\]",
        result.stderr.strip(),
    )
    direct = _bash("timeout 0.1s sleep 2")
    assert direct.returncode == 124
    assert "first_exit_code=124 exit_code=124" in direct.stderr


def test_observer_preserves_ordinary_commands_and_user_traps():
    for command, code, out, err in (
        ("timeout 2 printf hello | tail -1", 0, "hello", ""),
        ("timeout 2 false", 1, "", ""),
        ("exit 124", 124, "", ""),
        ("timeout 2 true; trap 'echo cleanup' EXIT", 0, "cleanup\n", ""),
    ):
        result = _bash(command)
        assert (result.returncode, result.stdout, result.stderr) == (code, out, err)

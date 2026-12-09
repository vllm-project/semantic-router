"""The loop skill's inline commands run as written.

An agent executes the `recipe-lab` commands in `SKILL.md` verbatim, so every
inline command must parse with the CLI's own parser: a missing required flag
would stop the agent at that step instead of starting the evaluation.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

from recipe_lab.cli import build_parser

SKILL = (
    Path(__file__).resolve().parents[3]
    / "tools"
    / "agent"
    / "skills"
    / "recipe-lab-loop"
    / "SKILL.md"
)

FENCE = re.compile(r"^[ \t]*```.*?^[ \t]*```", re.M | re.S)
SPAN = re.compile(r"`([^`]+)`", re.S)
PLACEHOLDER = re.compile(r"<[^>]+>")


def _inline_commands() -> list[str]:
    """Inline `recipe-lab ...` commands with their `<placeholders>` filled.

    Fenced blocks are YAML examples, not shell steps, so they are ignored.
    """
    prose = FENCE.sub("", SKILL.read_text(encoding="utf-8"))
    commands = []
    for span in SPAN.findall(prose):
        command = " ".join(span.split())
        if command.startswith("recipe-lab "):
            commands.append(PLACEHOLDER.sub("x", command))
    return commands


def test_skill_inline_commands_parse():
    commands = _inline_commands()
    assert commands, "the skill must show runnable recipe-lab commands"
    parser = build_parser()
    for command in commands:
        try:
            parser.parse_args(shlex.split(command)[1:])
        except SystemExit as exc:
            raise AssertionError(
                f"skill command is not runnable as written: {command}"
            ) from exc

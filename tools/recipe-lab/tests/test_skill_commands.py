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
from recipe_lab.loop import build_parser as build_loop_parser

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


def _parser_for(argv: list[str]):
    """The parser that owns the command's surface.

    `recipe-lab loop` dispatches to its own argparse surface
    (recipe_lab.loop.main), so it is audited against that parser instead of
    the top-level stub, which owns no arguments.
    """
    if argv[:1] == ["loop"]:
        return build_loop_parser(), argv[1:]
    return build_parser(), argv


def test_skill_inline_commands_parse():
    commands = _inline_commands()
    assert commands, "the skill must show runnable recipe-lab commands"
    for command in commands:
        parser, argv = _parser_for(shlex.split(command)[1:])
        try:
            parser.parse_args(argv)
        except SystemExit as exc:
            raise AssertionError(
                f"skill command is not runnable as written: {command}"
            ) from exc

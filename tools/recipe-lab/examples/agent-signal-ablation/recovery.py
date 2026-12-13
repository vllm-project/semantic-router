"""Prepare a tool-recovery recipe without running an experiment."""

import argparse
from pathlib import Path

import yaml
from recipe_lab.actions.tool_recovery import recovery_recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recipe")
    parser.add_argument("--repeat-limit", type=int, default=9)
    parser.add_argument("--rescue-calls", type=int, default=3)
    parser.add_argument(
        "--task-tool-calls",
        type=int,
        help="Deprecated; local recovery does not read task history",
    )
    parser.add_argument("--argument-repeat-limit", type=int, default=2)
    parser.add_argument("--probe-limit", type=int, default=4)
    args = parser.parse_args()
    result = recovery_recipe(
        yaml.safe_load(args.parent.read_text(encoding="utf-8")),
        recipe_name=args.recipe,
        repeat_limit=args.repeat_limit,
        rescue_calls=args.rescue_calls,
        task_tool_calls=args.task_tool_calls,
        argument_repeat_limit=args.argument_repeat_limit,
        probe_limit=args.probe_limit,
    )
    # Deliberately refuse to replace a frozen parent or another prepared recipe.
    with args.output.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(result, stream, allow_unicode=True, sort_keys=False)


if __name__ == "__main__":
    main()

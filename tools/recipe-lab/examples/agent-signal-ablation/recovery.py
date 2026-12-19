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
    parser.add_argument("--strong-decision", required=True)
    parser.add_argument("--repeat-limit", type=int, required=True)
    review = parser.add_mutually_exclusive_group()
    review.add_argument(
        "--confirm-failure-signal",
        help="Use this Noul deployment to review a first report and an exact retry",
    )
    review.add_argument(
        "--failure-signal", help="Clone this Noul signal for local review"
    )
    parser.add_argument(
        "--hold-steps", type=int, help="Optional bounded session window"
    )
    parser.add_argument(
        "--hold-exit",
        choices=("failure_clear", "repair", "progress"),
        default="failure_clear",
    )
    args = parser.parse_args()
    result = recovery_recipe(
        yaml.safe_load(args.parent.read_text(encoding="utf-8")),
        recipe_name=args.recipe,
        repeat_limit=args.repeat_limit,
        strong_decision=args.strong_decision,
        failure_signal=args.failure_signal,
        confirm_failure_signal=args.confirm_failure_signal,
        hold_steps=args.hold_steps,
        hold_exit=args.hold_exit,
    )
    # Deliberately refuse to replace a frozen parent or another prepared recipe.
    with args.output.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(result, stream, allow_unicode=True, sort_keys=False)


if __name__ == "__main__":
    main()

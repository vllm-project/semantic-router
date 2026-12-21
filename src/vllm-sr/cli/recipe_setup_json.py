"""Answer the Dashboard's recipe setup requests as JSON, from stdin.

``describe`` reads ``{"selection": …, "style": …}`` and prints the setup
document: each level and pool with the style's recommendations, and each
decision with its steps. ``compose`` reads the selection, the style and each
group's live models, and prints the Router config the recipe serves with them.
``harnesses`` prints the harnesses the setup document lists, with no recipe.
A refused request prints its reason and exits with REJECTED_EXIT_CODE.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from cli.recipe_link import RecipeError
from cli.recipe_setup import (
    RecipeSetup,
    RecipeSource,
    bind_running_config,
    harness_list,
    load_config,
)

# EX_DATAERR, as cli.builtin_recipes_json reports a refused request.
REJECTED_EXIT_CODE = 65


def _setup(request: dict[str, Any]) -> RecipeSetup:
    selection = request.get("selection")
    if not isinstance(selection, dict) or not selection.get("recipe"):
        raise ValueError("The request names no recipe")
    return RecipeSetup.from_dict(selection)


def describe(request: dict[str, Any], source: RecipeSource) -> str:
    setup = _setup(request)
    return json.dumps(
        source.document(setup, request.get("style") or None), indent=2, sort_keys=True
    )


def compose(request: dict[str, Any], source: RecipeSource) -> str:
    setup = _setup(request)
    groups = request.get("groups")
    if not isinstance(groups, dict):
        raise ValueError("The request lists no group of live models")
    composed = source.compose(setup, request.get("style") or setup.style, groups)
    if request.get("config_path"):
        composed = bind_running_config(load_config(request["config_path"]), composed)
    return source.render(composed)


def harnesses(source: RecipeSource) -> str:
    return json.dumps({"harnesses": harness_list(source)}, indent=2, sort_keys=True)


def main(argv: list[str] | None = None, source: RecipeSource | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("describe", "compose", "harnesses"))
    operation = parser.parse_args(argv).operation
    source = source or RecipeSource()
    try:
        if operation == "harnesses":
            sys.stdout.write(harnesses(source))
            return 0
        request = json.load(sys.stdin)
        if not isinstance(request, dict):
            raise ValueError("The request is not a JSON object")
        output = (
            describe(request, source)
            if operation == "describe"
            else compose(request, source)
        )
    except (RecipeError, ValueError, KeyError) as error:
        print(error)
        return REJECTED_EXIT_CODE
    sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

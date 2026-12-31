"""Emit the built-in Recipe listing as JSON for internal consumers.

``list`` prints the ``vllm-sr recipe builtin list`` document.
"""

from __future__ import annotations

import argparse
import json

from cli.builtin_recipes import list_builtin_recipes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("list",))
    parser.parse_args(argv)
    print(json.dumps(list_builtin_recipes(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

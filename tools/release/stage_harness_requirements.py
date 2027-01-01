#!/usr/bin/env python3
"""Stage the harness layer's requirements into the installable CLI package.

recipes/harnesses/<harness>.yaml is the one source of what each agent harness
needs from the Router. A wheel or sdist carries what those files say as
cli/harness_assets/harnesses.json, checked here by the same code connect reads
it with; the file is ignored by git and written only for packaging.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = REPO_ROOT / "recipes" / "harnesses"
CLI_ROOT = REPO_ROOT / "src" / "vllm-sr"
DESTINATION = CLI_ROOT / "cli" / "harness_assets" / "harnesses.json"
if str(CLI_ROOT) not in sys.path:
    sys.path.insert(0, str(CLI_ROOT))

from cli.harness_requirements import snapshot  # noqa: E402


def render() -> str:
    return json.dumps(snapshot(SOURCE), indent=2, sort_keys=True) + "\n"


def stage(check: bool = False) -> int:
    """Write (or, with check, compare) the packaged requirements; 0 when current."""
    try:
        text = render()
    except (OSError, ValueError) as error:
        print(f"harness requirements: {error}", file=sys.stderr)
        return 1
    current = DESTINATION.read_text(encoding="utf-8") if DESTINATION.is_file() else None
    if check:
        if current != text:
            print(f"{DESTINATION} is stale; run {Path(__file__).name}", file=sys.stderr)
            return 1
        return 0
    if current != text:
        DESTINATION.write_text(text, encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail when stale")
    return stage(check=parser.parse_args().check)


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI helper to export one content-free correlated durable agent bundle."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from bench.durable_agent_run.durable_agent import build_correlated_example_bundle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a correlated Replay + OTel + sr-bench durable agent bundle."
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination JSON file path.",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="durable-agent-export-") as tmp_dir:
        bundle = build_correlated_example_bundle(Path(tmp_dir))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

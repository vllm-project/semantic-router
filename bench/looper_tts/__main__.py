"""Validate, plan and report on Looper benchmarks offline."""

import argparse
import json
import sys
from pathlib import Path

from .config import validate_config
from .plan import build_plan
from .report import DEFAULT_RESAMPLES, DEFAULT_SEED, build_report
from .validation import ContractError, load_json, write_json


def _write(directory, filename, value):
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / filename
    if destination.exists():
        raise ContractError(f"refusing to overwrite {destination}")
    write_json(destination, value, exclusive=True)
    return str(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    validate = subparsers.add_parser(
        "validate", help="validate a JSON experiment config"
    )
    validate.add_argument("--config", required=True, type=Path)
    plan = subparsers.add_parser("plan", help="write an offline experiment manifest")
    plan.add_argument("--config", required=True, type=Path)
    plan.add_argument("--output", required=True, type=Path)
    plan.add_argument(
        "--code-revision", required=True, help="revision of the evaluated code"
    )
    report = subparsers.add_parser("report", help="compare arms in a frozen experiment")
    report.add_argument("--manifest", required=True, type=Path)
    report.add_argument("--records", required=True, type=Path)
    report.add_argument("--baseline", required=True, help="reference arm ID")
    report.add_argument("--seed", type=int, default=DEFAULT_SEED, help="bootstrap seed")
    report.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    report.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "report":
            result = build_report(
                load_json(args.manifest),
                load_json(args.records),
                args.baseline,
                seed=args.seed,
                resamples=args.resamples,
            )
            path = _write(args.output, "report.json", result)
            print(
                json.dumps({"report": path, "evidence_kind": result["evidence_kind"]})
            )
            return 0
        config = validate_config(load_json(args.config))
        if args.action == "validate":
            print(json.dumps({"id": config["id"], "valid": True}))
            return 0
        command = [
            "python",
            "-m",
            __package__,
            *(sys.argv[1:] if argv is None else argv),
        ]
        manifest = build_plan(config, args.code_revision, command)
        path = _write(args.output, "manifest.json", manifest)
        print(json.dumps({"manifest": path, "cells": len(manifest["matrix"])}))
        return 0
    except (OSError, ValueError, OverflowError) as error:
        print(f"looper-tts: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

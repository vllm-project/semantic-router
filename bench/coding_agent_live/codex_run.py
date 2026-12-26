"""Run Codex on Harbor tasks through the Router's Responses endpoint."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlsplit

BENCH_DIR = Path(__file__).resolve().parent.parent
DEFAULT_VERSION = "0.179.0"
AGENT_IMPORT_PATH = "coding_agent_live.codex_agent:RouterCodex"


def router_base(value: str) -> str:
    message = "expected an HTTP(S) Router base URL without credentials, query, fragment or /v1"
    try:
        url = urlsplit(value)
        valid = url.hostname
    except ValueError:
        valid = False
    if (
        not valid
        or url.scheme not in ("http", "https")
        or url.username is not None
        or url.query
        or url.fragment
        or url.path.rstrip("/").endswith("/v1")
        or any(c.isspace() for c in value)
    ):
        raise argparse.ArgumentTypeError(message)
    return value.rstrip("/")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Harbor task or dataset path")
    parser.add_argument(
        "--task",
        action="append",
        default=[],
        help="Task name (repeatable, default all)",
    )
    parser.add_argument(
        "--router-url",
        type=router_base,
        required=True,
        help="Router base URL visible from task containers, without /v1",
    )
    parser.add_argument("--model", required=True, help="Full Router model name")
    parser.add_argument(
        "--codex-version",
        default=DEFAULT_VERSION,
        help=f"Codex CLI version (default {DEFAULT_VERSION})",
    )
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--jobs-dir", type=Path, default=Path("jobs"))
    parser.add_argument("--job-name", required=True)
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the Harbor command and exit"
    )
    args = parser.parse_args(argv)
    # Harbor interpolates both arguments directly into container shell commands.
    if not re.fullmatch(r"[\w.][\w.:+-]*(?:/[\w.][\w.:+-]*)*", args.model):
        parser.error("invalid Router model name")
    if not re.fullmatch(r"\d+\.\d+\.\d+", args.codex_version):
        parser.error("expected a pinned Codex version (X.Y.Z)")
    return args


def restore_model(command: str, model: str) -> str:
    """Harbor 0.22 passes only the last model component to codex exec."""
    if "/" not in model or "codex exec " not in command:
        return command
    flags, separator, instruction = command.partition(" -- ")
    short = re.escape(model.rsplit("/", 1)[1])
    flags = re.sub(
        rf"(--model[= ]){short}(?= |$)", rf"\g<1>{shlex.quote(model)}", flags, count=1
    )
    return flags + separator + instruction


def harbor_command(args: argparse.Namespace) -> list[str]:
    config = {
        "model": args.model,
        "review_model": args.model,
        "web_search": "disabled",
        "model_reasoning_summary": "none",
        "model_provider": "vsr",
        "model_providers": {
            "vsr": {
                "name": "Router",
                "base_url": f"{args.router_url}/v1",
                "wire_api": "responses",
                "env_key": "OPENAI_API_KEY",
                "supports_websockets": False,
            }
        },
        "agents": {"enabled": False},
        "features": {"multi_agent": False},
    }
    command = [
        "harbor",
        "run",
        "-p",
        args.dataset,
        "-a",
        AGENT_IMPORT_PATH,
        "-m",
        args.model,
        "--ak",
        f"version={args.codex_version}",
        "--ak",
        f"config={json.dumps(config)}",
        "--ae",
        f"OPENAI_BASE_URL={args.router_url}/v1",
        "-k",
        str(args.attempts),
        "-n",
        str(args.concurrency),
        "-o",
        str(args.jobs_dir),
        "--job-name",
        args.job_name,
    ]
    for task in args.task:
        command.extend(["-i", task])
    return command


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    command = harbor_command(args)
    # Keep Harbor's host credentials out of the container, including on copy/paste.
    overrides = {
        "PYTHONPATH": str(BENCH_DIR),
        "OPENAI_API_KEY": "router",
        "CODEX_AUTH_JSON_PATH": "",
        "CODEX_FORCE_AUTH_JSON": "false",
    }
    if args.dry_run:
        print(
            shlex.join(["env", *(f"{k}={v}" for k, v in overrides.items()), *command])
        )
        return 0

    return subprocess.run(
        command, env={**os.environ, **overrides}, check=False
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())

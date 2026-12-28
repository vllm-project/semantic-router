#!/usr/bin/env python3
"""Example GPU entrypoint for an RSI agent. Fill in the LoRA loop."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--base-revision", default=os.environ.get("VLLM_SR_BASE_REVISION", "")
    )
    args = parser.parse_args()

    if not _gpu_available():
        raise SystemExit("signal-model adapter training requires a GPU node")
    records = args.snapshot / "records.jsonl"
    if not records.is_file():
        raise SystemExit(f"missing snapshot records: {records}")

    args.out.mkdir(parents=True, exist_ok=True)
    weights = args.out / f"{args.adapter}_lora.safetensors"
    raise SystemExit(
        "replace this stub with the agent GPU LoRA loop, then write "
        f"{weights.name}, adapter.json, and predictions.jsonl"
    )


def write_package(
    destination: Path, adapter: str, base_revision: str, weights: Path
) -> None:
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    manifest = {
        "schema": "vllm-sr.signal-adapter.v1",
        "adapter_name": adapter,
        "base_revision": base_revision,
        "weights_file": weights.name,
        "sha256": digest,
        "trainer": "agent",
    }
    (destination / "adapter.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def _gpu_available() -> bool:
    return Path("/dev/nvidia0").exists() or bool(os.environ.get("CUDA_VISIBLE_DEVICES"))


if __name__ == "__main__":
    main()

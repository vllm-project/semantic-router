"""Capture and bind one live signal-evidence packet for a development run."""

from __future__ import annotations

from pathlib import Path

import yaml

from recipe_lab.adapters.router_replay import fetch_config_hash, fetch_replays
from recipe_lab.core.loop_evidence import check, digest
from recipe_lab.evidence import signal_evidence


def decision_model(config):
    """Read the decision-model artifact declared by a v0.5 config."""
    catalog = (config.get("global") or {}).get("model_catalog") or {}
    system = catalog.get("system") or {}
    deployment = (system.get("decision_model") or {}).get("deployment")
    if not isinstance(deployment, str):
        return None
    item = (catalog.get("deployments") or {}).get(deployment) or {}
    artifact = item.get("artifact")
    return artifact if isinstance(artifact, str) else None


def run(args):
    """Fetch replays, verify the config binding and write the packet."""
    config_hash = fetch_config_hash(args.management_url)
    source = config_hash.get("source_config_hash")
    check(
        source == args.expect_config_sha256,
        "management API source config hash differs from the expected measurement",
    )
    model = None
    if args.config is not None:
        raw = Path(args.config).read_bytes()
        check(
            digest(raw) == source,
            "local config bytes differ from the management source config hash",
        )
        model = decision_model(yaml.safe_load(raw))
    if args.expect_decision_model is not None:
        check(
            model is not None and model == args.expect_decision_model,
            "decision model differs from the expected artifact",
        )
    records = fetch_replays(args.management_url)
    packet = signal_evidence.normalize(records)
    coverage = packet["coverage"]
    check(
        coverage["included"] > 0,
        "captured packet has no complete replay record",
    )
    packet["decision_model"] = model
    packet["router_config_sha256"] = source
    signal_evidence.write(packet, args.output)
    return {
        "schema": packet["schema"],
        "output": str(Path(args.output).resolve()),
        "coverage": coverage,
        "decision_model": model,
        "router_config_sha256": source,
    }

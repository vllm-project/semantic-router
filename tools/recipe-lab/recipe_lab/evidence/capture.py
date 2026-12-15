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


def measurement_coverage(scope, rows):
    """How many of one measurement's requests the packet actually observed."""
    seen = {signal_evidence.request_key(row) for row in rows}
    return len(set(scope) & seen), len(scope)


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
    measurement = getattr(args, "measurement", None)
    measurement_ratio = None
    if measurement is not None:
        from recipe_lab.loop import Ledger  # noqa: PLC0415
        from recipe_lab.search import exposure  # noqa: PLC0415

        measurement_row = Ledger(args.workspace).measure(measurement)
        check(
            measurement_row.get("config_sha256") == source,
            f"measurement {measurement} was recorded under another config",
        )
        scope = exposure.request_scope(measurement_row)
        check(scope, f"measurement {measurement} carries no harness request log")
        matched, expected = measurement_coverage(scope, packet["requests"])
        measurement_ratio = matched / expected
        minimum = getattr(args, "min_replay_coverage", 0.95)
        check(
            measurement_ratio >= minimum,
            f"packet covers {matched} of {expected} requests from {measurement} "
            f"({measurement_ratio:.0%} < {minimum:.0%})",
        )
        # The replay store outlives a config reload; keep only this run's rows
        # so pre-reload records are never stamped with the current config.
        packet["requests"] = [
            row
            for row in packet["requests"]
            if signal_evidence.request_key(row) in scope
        ]
        packet["coverage"] = {
            **coverage,
            "included": len(packet["requests"]),
            "excluded": {
                **coverage.get("excluded", {}),
                "outside_measurement": coverage["included"] - len(packet["requests"]),
            },
        }
    packet["decision_model"] = model
    packet["router_config_sha256"] = source
    signal_evidence.write(packet, args.output)
    return {
        "schema": packet["schema"],
        "output": str(Path(args.output).resolve()),
        "coverage": packet["coverage"],
        "decision_model": model,
        "router_config_sha256": source,
        "measurement": measurement,
        "measurement_coverage": (
            None if measurement_ratio is None else round(measurement_ratio, 4)
        ),
    }

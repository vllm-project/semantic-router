"""Observe-only LLM estimate commands."""

from __future__ import annotations

import json
from pathlib import Path

import click

from cli.estimate.eval_open import (
    evaluate_open_data,
    evaluate_plugin_harness,
    load_jsonl_raw,
)
from cli.estimate.labels import acquire_labels


def _load_json(path: Path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    return payload if isinstance(payload, list) else [payload]


@click.group()
def estimate() -> None:
    """Estimate next-call length and time. Results stay in observe mode."""


@estimate.command("labels")
@click.option(
    "--replay",
    type=click.Path(path_type=Path, exists=True),
    help="Replay records JSON or JSONL.",
)
@click.option(
    "--plugin-events",
    type=click.Path(path_type=Path, exists=True),
    help="Codex or Claude Code plugin tool-event batches, JSON or JSONL.",
)
@click.option("--json", "as_json", is_flag=True, help="Print the labels as JSON.")
def labels(replay: Path | None, plugin_events: Path | None, as_json: bool) -> None:
    """Collect LLM labels from replay and tool labels from harness plugins."""
    if replay is None and plugin_events is None:
        raise click.UsageError("pass --replay, --plugin-events, or both")
    payload = acquire_labels(
        _load_json(replay) if replay is not None else [],
        _load_json(plugin_events) if plugin_events is not None else [],
    )
    summary = {
        "llm_labels": len(payload["llm"]),
        "plugin_tool_labels": payload["plugin_tool_labels"],
        "plugin_timed_tool_labels": payload["plugin_timed_tool_labels"],
        "replay_tool_feature_labels": payload.get("replay_tool_feature_labels", 0),
    }
    if as_json:
        click.echo(json.dumps({**summary, "labels": payload}, ensure_ascii=False))
        return
    click.echo(
        "llm={llm_labels} plugin_tool={plugin_tool_labels} "
        "timed_tool={plugin_timed_tool_labels} "
        "replay_tool_features={replay_tool_feature_labels}".format(**summary)
    )


@estimate.command("eval")
@click.option("--lmcache", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--tracelab", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--tracelab-tools", type=click.Path(path_type=Path, exists=True))
@click.option(
    "--out", type=click.Path(path_type=Path), help="Write the report JSON here."
)
def eval_open(
    lmcache: Path, tracelab: Path, tracelab_tools: Path | None, out: Path | None
) -> None:
    """Evaluate observe estimates on the two open agent traces."""
    report = evaluate_open_data(lmcache, tracelab, tracelab_tools)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if out is not None:
        out.write_text(text + "\n", encoding="utf-8")
    click.echo(text)


@estimate.command("eval-plugin")
@click.option(
    "--llm",
    "llm_paths",
    multiple=True,
    type=click.Path(path_type=Path, exists=True),
    required=True,
)
@click.option(
    "--tools",
    "tool_paths",
    multiple=True,
    type=click.Path(path_type=Path, exists=True),
)
@click.option("--plugin-events", type=click.Path(path_type=Path, exists=True))
@click.option(
    "--out", type=click.Path(path_type=Path), help="Write the report JSON here."
)
def eval_plugin(
    llm_paths: tuple[Path, ...],
    tool_paths: tuple[Path, ...],
    plugin_events: Path | None,
    out: Path | None,
) -> None:
    """Check the estimator on plugin-backed Codex or Claude Code traces."""
    llm_rows = []
    tool_rows = []
    for path in llm_paths:
        llm_rows.extend(load_jsonl_raw(path))
    for path in tool_paths:
        tool_rows.extend(load_jsonl_raw(path))
    report = evaluate_plugin_harness(llm_rows, tool_rows)
    if plugin_events is not None:
        labels = acquire_labels([], _load_json(plugin_events))
        report["plugin_labels"] = {
            "plugin_tool_labels": labels["plugin_tool_labels"],
            "plugin_timed_tool_labels": labels["plugin_timed_tool_labels"],
            "harnesses": sorted(
                {row.get("harness") for row in labels["tool"] if row.get("harness")}
            ),
        }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if out is not None:
        out.write_text(text + "\n", encoding="utf-8")
    click.echo(text)

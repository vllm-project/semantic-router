"""Observe-only LLM estimate commands and the published forecast catalog."""

from __future__ import annotations

import json
from pathlib import Path

import click

from cli.estimate.behavior import ForecastEstimator
from cli.estimate.catalog import catalog
from cli.estimate.eval_open import (
    evaluate_open_data,
    evaluate_plugin_harness,
    load_jsonl_raw,
)
from cli.estimate.labels import acquire_labels
from cli.estimate.remaining import remaining_labels_from_replay


def _load_json(path: Path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    return payload if isinstance(payload, list) else [payload]


@click.group()
def estimate() -> None:
    """Estimate next-call length and remaining trajectory.

    Results stay in observe mode.
    """


@estimate.command("catalog")
@click.option("--json", "as_json", is_flag=True, help="Print the catalog as JSON.")
def estimate_catalog(as_json: bool) -> None:
    """Show what is predicted, the algorithm, whether routing uses it, and how."""
    rows = catalog()
    if as_json:
        click.echo(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    for row in rows:
        click.echo(row["name"])
        click.echo(f"  predicts: {row['predicts']}")
        click.echo(f"  algorithm: {row['algorithm']}")
        click.echo(f"  apply: {row['apply']}")
        click.echo(f"  use: {row['use']}")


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
        "remaining_labels": payload.get("remaining_labels", 0),
    }
    if as_json:
        click.echo(json.dumps({**summary, "labels": payload}, ensure_ascii=False))
        return
    click.echo(
        "llm={llm_labels} plugin_tool={plugin_tool_labels} "
        "timed_tool={plugin_timed_tool_labels} "
        "replay_tool_features={replay_tool_feature_labels} "
        "remaining={remaining_labels}".format(**summary)
    )


@estimate.command("remaining")
@click.option(
    "--replay",
    type=click.Path(path_type=Path, exists=True),
    required=True,
    help="Replay records JSON or JSONL.",
)
@click.option("--json", "as_json", is_flag=True, help="Print remaining labels as JSON.")
def remaining(replay: Path, as_json: bool) -> None:
    """Label remaining turns, steps, and tokens. Results stay in observe mode."""
    replay_rows = _load_json(replay)
    labels = remaining_labels_from_replay(replay_rows)
    acquired = acquire_labels(replay_rows, [])
    estimator = None
    if acquired["llm"] or labels:
        estimator = ForecastEstimator().fit(acquired["llm"], remaining_rows=labels)
    llm_by_id = {
        str(row.get("record_id")): row
        for row in acquired["llm"]
        if row.get("record_id") is not None
    }
    predictions = []
    if estimator is not None:
        for row in labels:
            joined = dict(llm_by_id.get(str(row.get("record_id")), {}))
            joined.update(row)
            predictions.append(estimator.predict(joined))
    payload = {
        "mode": "observe",
        "remaining_labels": len(labels),
        "labels": labels,
        "predictions": predictions,
    }
    if as_json:
        click.echo(json.dumps(payload, ensure_ascii=False))
        return
    click.echo(f"remaining={len(labels)} mode=observe")


@estimate.command("fit")
@click.option(
    "--replay",
    type=click.Path(path_type=Path, exists=True),
    required=True,
    help="Replay records JSON or JSONL.",
)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    required=True,
    help="Write the exported HistGBM forecast model here.",
)
def fit(replay: Path, out: Path) -> None:
    """Fit the unified behavior model and export it for live Forecast."""
    replay_rows = _load_json(replay)
    acquired = acquire_labels(replay_rows, [])
    remaining = remaining_labels_from_replay(replay_rows)
    estimator = ForecastEstimator().fit(acquired["llm"], remaining_rows=remaining)
    estimator.save_model(out)
    click.echo(f"wrote {out} heads={sorted(estimator.export_model()['heads'])}")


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

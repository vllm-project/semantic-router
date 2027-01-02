import importlib.util
from pathlib import Path

import pytest


def load_plot_module():
    module_path = Path(__file__).with_name("plot_session_routing_figures.py")
    spec = importlib.util.spec_from_file_location(
        "plot_session_routing_figures", module_path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_read_csv_parses_numbers_and_missing_cells(tmp_path):
    plot = load_plot_module()
    csv_path = tmp_path / "rows.csv"
    csv_path.write_text(
        "policy,switches,quality_delta,drift_switches\n"
        "single-turn,9709,0.0,\n"
        "acr-full,2011,-0.0453,574\n"
    )

    rows = plot.read_csv(csv_path)

    assert rows == [
        {
            "policy": "single-turn",
            "switches": 9709,
            "quality_delta": 0.0,
            "drift_switches": "",
        },
        {
            "policy": "acr-full",
            "switches": 2011,
            "quality_delta": -0.0453,
            "drift_switches": 574,
        },
    ]


def test_ordered_keeps_publication_policy_order():
    plot = load_plot_module()
    rows = [
        {"policy": "acr-full"},
        {"policy": "single-turn"},
        {"policy": "acr-initial"},
    ]

    ordered = plot.ordered(rows, "policy", plot.POLICY_ORDER)

    assert [row["policy"] for row in ordered] == [
        "single-turn",
        "acr-initial",
        "acr-full",
    ]


def test_agent_task_readiness_metrics_count_stale_summary():
    plot = load_plot_module()
    summary = {
        "requests": 96,
        "task_count": 6,
        "task_instances": 18,
        "missing_router_header_counts": {
            "x-vsr-selected-model": 0,
            "x-vsr-selected-decision": 0,
            "x-vsr-replay-id": 0,
            "confidence": 96,
            "context_tokens": 96,
        },
        "invalid_router_header_counts": {},
    }

    rows = plot.agent_task_readiness_metrics(
        summary,
        list(plot.DEFAULT_AGENT_TASK_HEADERS),
        plot.DEFAULT_MIN_AGENT_TASK_REQUESTS,
        plot.DEFAULT_MIN_AGENT_TASK_COUNT,
        plot.DEFAULT_MIN_AGENT_TASK_INSTANCES,
    )

    assert rows == [
        {
            "label": "requests",
            "actual": 96,
            "target": 489,
            "text": "96/489",
        },
        {
            "label": "task types",
            "actual": 6,
            "target": 28,
            "text": "6/28",
        },
        {
            "label": "scored instances",
            "actual": 18,
            "target": 84,
            "text": "18/84",
        },
        {
            "label": "diagnostics",
            "actual": 3,
            "target": 6,
            "text": "3/6 present",
        },
    ]


def test_agent_task_readiness_metrics_treat_missing_header_map_as_no_evidence():
    plot = load_plot_module()
    summary = {"requests": 489, "task_count": 28, "task_instances": 84}

    rows = plot.agent_task_readiness_metrics(
        summary,
        list(plot.DEFAULT_AGENT_TASK_HEADERS),
        plot.DEFAULT_MIN_AGENT_TASK_REQUESTS,
        plot.DEFAULT_MIN_AGENT_TASK_COUNT,
        plot.DEFAULT_MIN_AGENT_TASK_INSTANCES,
    )

    assert rows[-1]["label"] == "diagnostics"
    assert rows[-1]["actual"] == 0


def capture_saved_axes(monkeypatch, plot):
    """Capture figure axes before the renderer closes the figure."""
    captured = []
    original_save = plot.save

    def capture_save(fig, output, dpi):
        captured.extend(fig.axes)
        original_save(fig, output, dpi)

    monkeypatch.setattr(plot, "save", capture_save)
    return captured


def test_render_matrix_handles_empty_switch_reduction(tmp_path, monkeypatch):
    plot = load_plot_module()
    output = tmp_path / "matrix.png"

    rows = [
        {
            "scenario": "balanced",
            "switch_reduction_pct": "",
            "baseline_switches": 0,
            "agentic_switches": 0,
        },
        {
            "scenario": "tool-heavy",
            "switch_reduction_pct": 50.0,
            "baseline_switches": 4,
            "agentic_switches": 2,
        },
    ]

    captured = capture_saved_axes(monkeypatch, plot)
    plot.render_matrix(rows, output, dpi=72)

    assert output.exists()
    assert output.stat().st_size > 0
    assert len(captured) == 1
    ax = captured[0]
    assert any("N/A" in item.get_text() for item in ax.texts)
    assert any(abs(bar.get_width() - 50.0) < 1e-9 for bar in ax.patches)


def test_render_matrix_handles_none_switch_reduction(tmp_path, monkeypatch):
    plot = load_plot_module()
    output = tmp_path / "matrix.png"

    rows = [
        {
            "scenario": "balanced",
            "switch_reduction_pct": None,
            "baseline_switches": 0,
            "agentic_switches": 0,
        },
        {
            "scenario": "tool-heavy",
            "switch_reduction_pct": 50.0,
            "baseline_switches": 4,
            "agentic_switches": 2,
        },
    ]

    captured = capture_saved_axes(monkeypatch, plot)
    plot.render_matrix(rows, output, dpi=72)

    assert output.exists()
    assert output.stat().st_size > 0
    assert len(captured) == 1
    ax = captured[0]
    assert any("N/A" in item.get_text() for item in ax.texts)
    assert any(abs(bar.get_width() - 50.0) < 1e-9 for bar in ax.patches)


def test_render_synthetic_headline_handles_missing_and_zero_percentages(
    tmp_path, monkeypatch
):
    plot = load_plot_module()
    output = tmp_path / "headline.png"

    overall = {
        "turns": 100,
        "switch_reduction_pct": None,
        "cost_reduction_pct": 0.0,
    }

    captured = capture_saved_axes(monkeypatch, plot)
    plot.render_synthetic_headline(overall, output, dpi=72)

    assert output.exists()
    assert output.stat().st_size > 0
    labels = [item.get_text() for item in captured[0].texts]
    assert "N/A" in labels
    assert "0.0%" in labels


def test_render_ablation_cost_quality_handles_missing_metrics(tmp_path, monkeypatch):
    plot = load_plot_module()
    output = tmp_path / "ablation.png"

    rows = [
        {
            "policy": "single-turn",
            "cost_reduction_pct": None,
            "quality_delta": None,
        },
        {
            "policy": "sticky-session",
            "cost_reduction_pct": 20.0,
            "quality_delta": 0.01,
        },
        {
            "policy": "acr-initial",
            "cost_reduction_pct": 30.0,
            "quality_delta": 0.02,
        },
        {
            "policy": "acr-full",
            "cost_reduction_pct": 40.0,
            "quality_delta": 0.03,
        },
    ]

    captured = capture_saved_axes(monkeypatch, plot)
    plot.render_ablation_cost_quality(rows, output, dpi=72)

    assert output.exists()
    assert output.stat().st_size > 0
    labels = [item.get_text() for item in captured[0].texts]
    assert "N/A" in labels
    assert "Q N/A" in labels
    assert "20.0%" in labels
    assert "Q +0.010" in labels


def test_render_seed_stability_handles_missing_metrics(tmp_path, monkeypatch):
    plot = load_plot_module()
    output = tmp_path / "seed-stability.png"

    rows = [
        {
            "scenario": "balanced",
            "seed": 1,
            "switch_reduction_pct": None,
            "quality_delta": None,
        },
        {
            "scenario": "balanced",
            "seed": 2,
            "switch_reduction_pct": 50.0,
            "quality_delta": 0.02,
        },
        {
            "scenario": "tool-heavy",
            "seed": 1,
            "switch_reduction_pct": None,
            "quality_delta": None,
        },
    ]

    captured = capture_saved_axes(monkeypatch, plot)
    plot.render_seed_stability(rows, output, dpi=72)

    assert output.exists()
    assert output.stat().st_size > 0
    ax = captured[0]
    labels = [item.get_text() for item in ax.texts]
    figure_labels = [item.get_text() for item in ax.figure.texts]

    assert any("Switch reduction: N/A" in label for label in labels)
    assert any("Q N/A" in label for label in labels)

    assert any(
        "Missing seed metrics:" in label
        and "balanced: switch N/A 1, quality N/A 1" in label
        and "tool-heavy: switch N/A 1, quality N/A 1" in label
        for label in figure_labels
    )
    assert any(
        abs(float(point[0]) - 50.0) < 1e-9
        for collection in ax.collections
        for point in collection.get_offsets()
    )


def test_render_amd_overhead_handles_missing_p95(tmp_path, monkeypatch):
    plot = load_plot_module()
    output = tmp_path / "amd-overhead.png"

    comparisons = [
        {
            "label": "missing-p95",
            "router_overhead_ms": {"p95": None},
        },
        {
            "label": "valid-p95",
            "router_overhead_ms": {"p95": 2.5},
        },
    ]

    captured_axes = []
    original_load_pyplot = plot.load_pyplot

    def capture_load_pyplot():
        pyplot, other = original_load_pyplot()
        original_subplots = pyplot.subplots

        def capture_subplots(*args, **kwargs):
            figure, axes = original_subplots(*args, **kwargs)
            captured_axes.append(axes)
            return figure, axes

        monkeypatch.setattr(pyplot, "subplots", capture_subplots)
        return pyplot, other

    monkeypatch.setattr(plot, "load_pyplot", capture_load_pyplot)

    plot.render_amd_overhead(comparisons, output, dpi=72)

    assert output.exists()
    assert output.stat().st_size > 0

    ax = captured_axes[-1]
    na_labels = [text for text in ax.texts if text.get_text() == "N/A"]

    assert len(na_labels) == 1
    assert na_labels[0].get_position()[0] == 0.02
    assert len(ax.patches) >= 1

    all_missing_output = tmp_path / "amd-overhead-all-missing.png"
    all_missing = [
        {
            "label": "missing-p95",
            "router_overhead_ms": {"p95": None},
        },
    ]

    plot.render_amd_overhead(all_missing, all_missing_output, dpi=72)

    assert all_missing_output.exists()
    assert all_missing_output.stat().st_size > 0

    all_missing_ax = captured_axes[-1]
    all_missing_labels = [
        text for text in all_missing_ax.texts if text.get_text() == "N/A"
    ]

    assert len(all_missing_labels) == 1
    assert all_missing_labels[0].get_position()[0] == 0.02


def test_render_agent_task_handles_missing_p95(tmp_path, monkeypatch):
    plot = load_plot_module()
    output = tmp_path / "agent-task.png"

    summary = {
        "task_exact_successes": 8,
        "task_instances": 10,
        "successes": 10,
    }
    comparison = {
        "router_overhead_ms": {"p95": None},
    }

    captured = capture_saved_axes(monkeypatch, plot)
    plot.render_agent_task(summary, comparison, output, dpi=72)

    assert output.exists()
    assert output.stat().st_size > 0
    assert any("p95 overhead N/A" in item.get_text() for item in captured[0].texts)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        (0, 0.0),
        (0.0, 0.0),
        ("12.5", 12.5),
    ],
)
def test_optional_float_handles_missing_and_valid_values(value, expected):
    plot = load_plot_module()
    assert plot.optional_float(value) == expected


def test_optional_float_rejects_invalid_nonempty_value():
    plot = load_plot_module()
    with pytest.raises(ValueError):
        plot.optional_float("invalid")


@pytest.mark.parametrize("missing_rate", [None, ""])
def test_render_disruptions_handles_missing_recovery_rate(
    tmp_path, missing_rate, monkeypatch
):
    plot = load_plot_module()
    output = tmp_path / "disruptions.png"

    rows = [
        {
            "label": "no-errors",
            "session_recovery_rate_after_error": missing_rate,
            "status_counts": {"503": 0},
        },
        {
            "label": "recovered",
            "session_recovery_rate_after_error": 1.0,
            "status_counts": {"503": 2},
        },
    ]

    captured = capture_saved_axes(monkeypatch, plot)
    plot.render_disruptions(rows, output, dpi=72)

    assert output.exists()
    assert output.stat().st_size > 0
    assert len(captured) == 1
    ax = captured[0]
    annotations = [item.get_text() for item in ax.texts]
    assert any(text.startswith("N/A (") and "x 503)" in text for text in annotations)
    assert any("100% (2 x 503)" in text for text in annotations)
    assert any(abs(bar.get_width() - 100.0) < 1e-9 for bar in ax.patches)


def test_render_ablation_cost_quality_shows_na_when_all_metrics_missing(
    monkeypatch,
):
    plot = load_plot_module()

    rows = [
        {
            "policy": "single-turn",
            "cost_reduction_pct": None,
            "quality_delta": None,
        },
        {
            "policy": "sticky-session",
            "cost_reduction_pct": None,
            "quality_delta": None,
        },
        {
            "policy": "acr-initial",
            "cost_reduction_pct": None,
            "quality_delta": None,
        },
        {
            "policy": "acr-full",
            "cost_reduction_pct": None,
            "quality_delta": None,
        },
    ]

    captured = {}

    def capture_figure(fig, output, dpi):
        ax = fig.axes[0]
        captured["ylim"] = ax.get_ylim()
        captured["texts"] = [text.get_text() for text in ax.texts]

    monkeypatch.setattr(plot, "save", capture_figure)

    plot.render_ablation_cost_quality(rows, Path("unused.png"), dpi=72)

    assert captured["ylim"][1] >= 5
    assert captured["texts"].count("N/A") == 4
    assert captured["texts"].count("Q N/A") == 4


def test_render_agent_task_omits_p95_without_comparison(tmp_path, monkeypatch):
    plot = load_plot_module()
    output = tmp_path / "agent-task-no-comparison.png"

    summary = {
        "task_exact_successes": 8,
        "task_instances": 10,
        "successes": 10,
    }

    captured = capture_saved_axes(monkeypatch, plot)
    plot.render_agent_task(summary, None, output, dpi=72)

    assert output.exists()
    assert output.stat().st_size > 0
    assert not any("p95 overhead" in item.get_text() for item in captured[0].texts)

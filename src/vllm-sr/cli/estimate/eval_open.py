"""Session-holdout length evaluation on the two open agent traces."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median

from cli.estimate.features import encode_maps, feature_row
from cli.estimate.predictor import (
    N_BUCKETS,
    ObserveEstimator,
    _fit_regressor,
    _predict_one,
    bucket_id,
    quantile_edges,
)


def load_jsonl_raw(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def load_jsonl(path: Path) -> list[dict]:
    return prepare_llm(load_jsonl_raw(path))


def prepare_llm(rows: list[dict]) -> list[dict]:
    """Fill previous-call length inside a session. The estimator does not read traces."""
    prepared = []
    last: dict[str, float] = {}
    for row in rows:
        item = dict(row)
        session = str(item.get("session_id") or "")
        if item.get("last_len") is None and item.get("last_text") is not None:
            item["last_len"] = len(item.get("last_text") or "")
        if item.get("user_len") is None and item.get("user_text") is not None:
            item["user_len"] = len(item.get("user_text") or "")
        if item.get("text_len") is None and (
            item.get("last_len") is not None or item.get("user_len") is not None
        ):
            item["text_len"] = float(
                (item.get("last_len") or 0) + (item.get("user_len") or 0)
            )
        if item.get("turn_index") is None and item.get("llm_index") is not None:
            item["turn_index"] = item.get("llm_index")
        if item.get("prev_completion") is None and session in last:
            item["prev_completion"] = last[session]
        if item.get("completion_tokens") is not None and session:
            last[session] = float(item["completion_tokens"])
        prepared.append(item)
    return prepared


def session_split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    sessions = sorted({row["session_id"] for row in rows if row.get("session_id")})
    hold = set(sessions[::5])
    train = [row for row in rows if row.get("session_id") not in hold]
    test = [row for row in rows if row.get("session_id") in hold]
    return train, test


def _mae(pairs: list[tuple[float, float]]) -> float:
    return (
        sum(abs(actual - pred) for actual, pred in pairs) / len(pairs) if pairs else 0.0
    )


def _medae(pairs: list[tuple[float, float]]) -> float:
    errors = sorted(abs(actual - pred) for actual, pred in pairs)
    return float(median(errors)) if errors else 0.0


def _score(actual: list[float], pred: list[float]) -> dict:
    pairs = list(zip(actual, pred, strict=True))
    mean_actual = sum(actual) / len(actual) if actual else 0.0
    return {
        "n": len(pairs),
        "mae": round(_mae(pairs), 3),
        "medae": round(_medae(pairs), 3),
        "mean_actual": round(mean_actual, 3),
        "mae_over_mean": round((_mae(pairs) / mean_actual) if mean_actual else 0.0, 4),
    }


def _median_table(train: list[dict], fields: tuple[str, ...]) -> tuple[dict, float]:
    buckets: dict[tuple, list[float]] = {}
    values = []
    for row in train:
        value = float(row["completion_tokens"])
        values.append(value)
        buckets.setdefault(tuple(row.get(field) for field in fields), []).append(value)
    table = {key: float(median(group)) for key, group in buckets.items()}
    return table, float(median(values)) if values else 0.0


def evaluate_length(rows: list[dict]) -> dict:
    train, test = session_split(rows)
    actual = [float(row["completion_tokens"]) for row in test]
    global_med = float(median(float(row["completion_tokens"]) for row in train))
    model_table, model_default = _median_table(train, ("harness", "model"))
    maps = encode_maps(train)
    model = _fit_regressor(
        [feature_row(row, maps) for row in train],
        [float(row["completion_tokens"]) for row in train],
        log_target=True,
    )
    hist_pred = [_predict_one(model, feature_row(row, maps)) for row in test]
    edges = quantile_edges(
        [float(row["completion_tokens"]) for row in train], N_BUCKETS
    )
    exact = adjacent = 0
    for row, pred in zip(test, hist_pred, strict=True):
        truth = bucket_id(float(row["completion_tokens"]), edges)
        guess = bucket_id(pred, edges)
        exact += int(truth == guess)
        adjacent += int(abs(truth - guess) <= 1)
    estimator = ObserveEstimator().fit(train)
    observe = estimator.predict(test[0]) if test else {}
    return {
        "n_train": len(train),
        "n_test": len(test),
        "train_sessions": len({row["session_id"] for row in train}),
        "test_sessions": len({row["session_id"] for row in test}),
        "split": "session_holdout_every_5th",
        "mode": "observe",
        "methods": {
            "global_median": _score(actual, [global_med] * len(test)),
            "harness_model_median": _score(
                actual,
                [
                    model_table.get(
                        (row.get("harness"), row.get("model")), model_default
                    )
                    for row in test
                ],
            ),
            "histgbm_log": _score(actual, hist_pred),
        },
        "bucket_5": {
            "exact_acc": round(exact / len(test), 4) if test else 0.0,
            "adjacent_acc": round(adjacent / len(test), 4) if test else 0.0,
            "edges": edges,
        },
        "observe_example": {
            "mode": observe.get("mode"),
            "expected_output_length": observe.get("expected_output_length"),
            "output_length": observe.get("output_length"),
        },
        "enough_for_apply": False,
    }


def evaluate_tool_time(rows: list[dict]) -> dict:
    train, test = session_split(rows)
    estimator = ObserveEstimator().fit(
        [
            {
                "completion_tokens": 1,
                "harness": row.get("harness"),
                "model": row.get("model"),
                "session_id": row.get("session_id"),
            }
            for row in train
        ],
        train,
    )
    actual = [float(row["exec_ms"]) for row in test]
    pred = [
        float(
            estimator.predict(
                {"harness": row.get("harness"), "model": row.get("model")},
                row,
            )["tool_ms"]
            or 0.0
        )
        for row in test
    ]
    global_med = float(median(float(row["exec_ms"]) for row in train)) if train else 0.0
    method = (
        "histgbm_log" if estimator.tool_model is not None else "harness_tool_median"
    )
    return {
        "n_train": len(train),
        "n_test": len(test),
        "methods": {
            "global_median": _score(actual, [global_med] * len(test)),
            method: _score(actual, pred),
        },
    }


def _llm_ok(row: dict) -> bool:
    return row.get("completion_tokens") is not None and row.get("session_id")


def evaluate_plugin_harness(
    llm_rows: list[dict], tool_rows: list[dict] | None = None
) -> dict:
    """Holdout check that the same estimator can use one plugin-backed harness."""
    llm_rows = prepare_llm([row for row in llm_rows if _llm_ok(row)])
    tool_rows = [
        row
        for row in (tool_rows or [])
        if row.get("exec_ms") is not None and row.get("session_id")
    ]
    length = evaluate_length(llm_rows)
    timed = [row for row in llm_rows if row.get("duration_ms") is not None]
    time_report = None
    if timed:
        train, test = session_split(timed)
        estimator = ObserveEstimator().fit(train, [])
        actual = [float(row["duration_ms"]) for row in test]
        pred = [float(estimator.predict(row)["llm_ms"] or 0.0) for row in test]
        global_med = (
            float(median(float(row["duration_ms"]) for row in train)) if train else 0.0
        )
        time_report = {
            "n_train": len(train),
            "n_test": len(test),
            "methods": {
                "global_median": _score(actual, [global_med] * len(test)),
                "histgbm_log": _score(actual, pred),
            },
        }
    tools = evaluate_tool_time(tool_rows) if tool_rows else None
    harnesses = sorted({str(row.get("harness") or "") for row in llm_rows})
    return {
        "mode": "observe",
        "harnesses": harnesses,
        "n_llm": len(llm_rows),
        "n_tool": len(tool_rows),
        "length": length,
        "llm_time": time_report,
        "tool_time": tools,
        "enough_for_apply": False,
    }


def evaluate_open_data(
    lmcache_llm: Path, tracelab_llm: Path, tracelab_tools: Path | None = None
) -> dict:
    report = {
        "mode": "observe",
        "lmcache": evaluate_length(load_jsonl(lmcache_llm)),
        "tracelab": evaluate_length(load_jsonl(tracelab_llm)),
    }
    if tracelab_tools is not None and tracelab_tools.exists():
        report["tracelab_tool_time"] = evaluate_tool_time(load_jsonl(tracelab_tools))
    return report

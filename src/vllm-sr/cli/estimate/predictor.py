"""Harness-agnostic observe estimator for the next LLM call and tool."""

from __future__ import annotations

import os
from statistics import median

from cli.estimate.features import (
    encode_maps,
    encode_tool_maps,
    feature_row,
    tool_feature_row,
)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

N_BUCKETS = 5
MIN_GBM_ROWS = 30
TOOL_PROB_THRESHOLD = 0.5


def quantile_edges(values: list[float], n_buckets: int = N_BUCKETS) -> list[float]:
    if not values:
        return []
    ordered = sorted(values)
    edges = []
    for index in range(1, n_buckets):
        edges.append(
            ordered[min(len(ordered) - 1, int(len(ordered) * index / n_buckets))]
        )
    return edges


def bucket_id(value: float, edges: list[float]) -> int:
    for index, edge in enumerate(edges):
        if value <= edge:
            return index
    return len(edges)


def _median(values: list[float], default: float = 0.0) -> float:
    return float(median(values)) if values else default


def _hist_model(log_target: bool, quantile: float | None = None):
    from sklearn.ensemble import (  # noqa: PLC0415 - optional estimate extra
        HistGradientBoostingRegressor,
    )

    kwargs = {
        "max_depth": 6,
        "learning_rate": 0.06,
        "max_iter": 200,
        "min_samples_leaf": 20,
        "l2_regularization": 0.1,
        "early_stopping": False,
        "random_state": 19,
    }
    if quantile is None:
        return (
            HistGradientBoostingRegressor(loss="absolute_error", **kwargs),
            log_target,
        )
    return (
        HistGradientBoostingRegressor(loss="quantile", quantile=quantile, **kwargs),
        False,
    )


def _fit_regressor(features, targets, log_target: bool, quantile: float | None = None):
    import numpy as np  # noqa: PLC0415 - optional estimate extra

    model, use_log = _hist_model(log_target, quantile)
    y = np.asarray(targets, dtype=float)
    if use_log:
        y = np.log1p(np.maximum(y, 0.0))
    model.fit(np.asarray(features, dtype=float), y)
    model._log_target = use_log
    return model


def _predict_one(model, features: list[float]) -> float:
    import numpy as np  # noqa: PLC0415 - optional estimate extra

    pred = float(model.predict(np.asarray([features], dtype=float))[0])
    if getattr(model, "_log_target", False):
        pred = float(np.expm1(pred))
    return max(0.0, pred)


def _group_median(
    rows: list[dict], key: str, fields: tuple[str, ...]
) -> tuple[dict, float]:
    buckets: dict[tuple, list[float]] = {}
    values = []
    for row in rows:
        if row.get(key) is None:
            continue
        value = float(row[key])
        values.append(value)
        buckets.setdefault(tuple(row.get(field) for field in fields), []).append(value)
    table = {item: _median(group) for item, group in buckets.items()}
    return table, _median(values)


class ObserveEstimator:
    """Fit and serve length and time estimates. Mode stays observe."""

    def __init__(self) -> None:
        self.fitted = False
        self.maps: dict = {}
        self.tool_maps: dict = {}
        self.length_edges: list[float] = []
        self.length_model = None
        self.length_p90_model = None
        self.llm_time_model = None
        self.tool_model = None
        self.length_table, self.length_default = {}, 0.0
        self.time_table, self.time_default = {}, 0.0
        self.tool_table, self.tool_default = {}, 0.0
        self.tpot_ms = 20.0
        self.ttft_ms = 50.0

    def fit(
        self, llm_rows: list[dict], tool_rows: list[dict] | None = None
    ) -> ObserveEstimator:
        llm_rows = [row for row in llm_rows if row.get("completion_tokens") is not None]
        tool_rows = [row for row in (tool_rows or []) if row.get("exec_ms") is not None]
        if not llm_rows:
            raise ValueError("length labels are required")
        self.length_model = None
        self.length_p90_model = None
        self.llm_time_model = None
        self.tool_model = None
        self.tool_maps = {}
        self.tool_table, self.tool_default = {}, 0.0
        self.maps = encode_maps(llm_rows)
        lengths = [float(row["completion_tokens"]) for row in llm_rows]
        self.length_edges = quantile_edges(lengths, N_BUCKETS)
        self.length_table, self.length_default = _group_median(
            llm_rows, "completion_tokens", ("harness", "model")
        )
        timed = [row for row in llm_rows if row.get("duration_ms") is not None]
        self.time_table, self.time_default = _group_median(
            timed, "duration_ms", ("harness", "model")
        )
        tpots = []
        ttfts = []
        for row in timed:
            tokens = float(row["completion_tokens"])
            duration = float(row["duration_ms"])
            if row.get("first_token_ms") is not None:
                ttfts.append(float(row["first_token_ms"]))
            if tokens > 0 and duration > 0:
                tpots.append(duration / tokens)
        self.ttft_ms = _median(ttfts, 50.0)
        self.tpot_ms = _median(tpots, 20.0)
        features = [feature_row(row, self.maps) for row in llm_rows]
        try:
            if len(llm_rows) >= MIN_GBM_ROWS:
                self.length_model = _fit_regressor(features, lengths, log_target=True)
                self.length_p90_model = _fit_regressor(
                    features, lengths, log_target=False, quantile=0.9
                )
                if len(timed) >= MIN_GBM_ROWS:
                    self.llm_time_model = _fit_regressor(
                        [feature_row(row, self.maps) for row in timed],
                        [float(row["duration_ms"]) for row in timed],
                        log_target=True,
                    )
        except Exception:
            self.length_model = None
            self.length_p90_model = None
            self.llm_time_model = None
        if tool_rows:
            self.tool_maps = encode_tool_maps(tool_rows)
            self.tool_table, self.tool_default = _group_median(
                tool_rows, "exec_ms", ("harness", "tool_name")
            )
            try:
                if len(tool_rows) >= MIN_GBM_ROWS:
                    self.tool_model = _fit_regressor(
                        [tool_feature_row(row, self.tool_maps) for row in tool_rows],
                        [float(row["exec_ms"]) for row in tool_rows],
                        log_target=True,
                    )
            except Exception:
                self.tool_model = None
        self.fitted = True
        return self

    def predict(self, llm_row: dict, tool_row: dict | None = None) -> dict:
        if not self.fitted:
            raise RuntimeError("ObserveEstimator is not fitted")
        features = feature_row(llm_row, self.maps)
        key = (llm_row.get("harness"), llm_row.get("model"))
        if self.length_model is not None:
            length = _predict_one(self.length_model, features)
        else:
            length = self.length_table.get(key, self.length_default)
        if self.length_p90_model is not None:
            p90 = max(length, _predict_one(self.length_p90_model, features))
        else:
            p90 = max(length, self.length_default)
        if self.llm_time_model is not None:
            llm_ms = _predict_one(self.llm_time_model, features)
        elif llm_row.get("duration_ms") is None and self.time_default:
            llm_ms = self.ttft_ms + length * self.tpot_ms
        else:
            llm_ms = self.time_table.get(key, self.ttft_ms + length * self.tpot_ms)
        tool_ms = None
        if tool_row is not None:
            tool_key = (tool_row.get("harness"), tool_row.get("tool_name"))
            if self.tool_model is not None:
                tool_ms = _predict_one(
                    self.tool_model, tool_feature_row(tool_row, self.tool_maps)
                )
            else:
                tool_ms = self.tool_table.get(tool_key, self.tool_default)
        bucket = bucket_id(length, self.length_edges) if self.length_edges else None
        lo = None if bucket in (None, 0) else self.length_edges[bucket - 1]
        hi = (
            None
            if bucket is None or bucket >= len(self.length_edges)
            else self.length_edges[bucket]
        )
        p_tool = (
            1.0
            if tool_row is not None
            else (1.0 if llm_row.get("had_tool_call") else 0.0)
        )
        gap = float(llm_ms) + (
            float(tool_ms)
            if tool_ms is not None and p_tool >= TOOL_PROB_THRESHOLD
            else 0.0
        )
        return {
            "mode": "observe",
            "source": "vllm-sr",
            "harness": llm_row.get("harness"),
            "model": llm_row.get("model"),
            "output_length": round(length),
            "output_length_p90": round(p90),
            "output_length_bucket": bucket,
            "output_length_bucket_lo": lo,
            "output_length_bucket_hi": hi,
            "n_buckets": (len(self.length_edges) + 1) if self.length_edges else None,
            "llm_ms": llm_ms,
            "p_tool": p_tool,
            "tool_ms": tool_ms,
            "return_gap_ms": gap,
            "confidence": 0.5 if self.length_model is None else 0.7,
            "expected_output_length": None,
        }

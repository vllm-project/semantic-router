"""Unified agent and LLM behavior estimator.

One HistGradientBoosting family predicts next-call length, latency, tool use,
remaining instruction steps, and remaining user turns. Main-agent and subagent
rows stay separable through request_class and session scope.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from cli.estimate.features import CAT_FIELDS, NUM_FIELDS, encode_maps, feature_row
from cli.estimate.predictor import (
    MIN_GBM_ROWS,
    ObserveEstimator,
    _fit_regressor,
    _predict_one,
)

HEAD_NEXT_OUTPUT = "next_output_tokens"
HEAD_NEXT_LLM_MS = "next_llm_ms"
HEAD_NEXT_TOOL = "next_tool"
HEAD_REMAINING_STEPS = "remaining_steps"
HEAD_REMAINING_TURNS = "remaining_turns"


def _join_remaining(
    llm_rows: list[dict], remaining_rows: list[dict] | None
) -> list[dict]:
    by_id = {}
    for row in remaining_rows or []:
        key = row.get("record_id") or row.get("id")
        if key is not None:
            by_id[str(key)] = row
    joined = []
    for index, row in enumerate(llm_rows):
        item = dict(row)
        extra = None
        key = item.get("record_id") or item.get("id")
        if key is not None:
            extra = by_id.get(str(key))
        if extra is None and remaining_rows and index < len(remaining_rows):
            extra = remaining_rows[index]
        if extra:
            for field in (
                "remaining_steps",
                "remaining_turns",
                "remaining_tokens",
                "scope",
                "turn_index",
            ):
                if extra.get(field) is not None and item.get(field) is None:
                    item[field] = extra[field]
        joined.append(item)
    if not llm_rows and remaining_rows:
        return [dict(row) for row in remaining_rows]
    return joined


def _fit_classifier(features, targets):
    from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: PLC0415

    model = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.06,
        max_iter=200,
        min_samples_leaf=20,
        l2_regularization=0.1,
        early_stopping=False,
        random_state=19,
    )
    model.fit(features, targets)
    return model


def export_hist_head(
    model, *, log_target: bool = False, classifier: bool = False
) -> dict:
    trees = []
    for iteration in model._predictors:
        nodes = []
        for node in iteration[0].nodes:
            nodes.append(
                {
                    "feature": int(node["feature_idx"]),
                    "bin_threshold": int(node["bin_threshold"]),
                    "left": int(node["left"]),
                    "right": int(node["right"]),
                    "leaf": bool(node["is_leaf"]),
                    "value": float(node["value"]),
                    "missing_left": bool(node["missing_go_to_left"]),
                }
            )
        trees.append(nodes)
    return {
        "log_target": log_target,
        "classifier": classifier,
        "baseline": float(model._baseline_prediction.reshape(-1)[0]),
        "bin_thresholds": [
            list(map(float, thresholds))
            for thresholds in model._bin_mapper.bin_thresholds_
        ],
        "missing_bin": 255,
        "trees": trees,
    }


class ForecastEstimator(ObserveEstimator):
    """Fit every live forecast target with one feature map and GBM family."""

    def __init__(self) -> None:
        super().__init__()
        self.tool_prob_model = None
        self.remaining_steps_model = None
        self.remaining_turns_model = None

    def fit(
        self,
        llm_rows: list[dict],
        tool_rows: list[dict] | None = None,
        remaining_rows: list[dict] | None = None,
    ) -> ForecastEstimator:
        rows = _join_remaining(llm_rows, remaining_rows)
        labeled = [row for row in rows if row.get("completion_tokens") is not None]
        if labeled:
            super().fit(labeled, tool_rows)
        elif remaining_rows:
            self.maps = encode_maps(rows or remaining_rows)
            self.fitted = True
        else:
            raise ValueError("length labels are required")
        self.tool_prob_model = None
        self.remaining_steps_model = None
        self.remaining_turns_model = None
        labeled_tool = [
            row
            for row in rows
            if row.get("had_tool_call") is not None
            or row.get("completion_tokens") is not None
        ]
        tool_targets = [1 if row.get("had_tool_call") else 0 for row in labeled_tool]
        features = [feature_row(row, self.maps) for row in labeled_tool]
        try:
            if len(labeled_tool) >= MIN_GBM_ROWS and len(set(tool_targets)) == 2:
                self.tool_prob_model = _fit_classifier(features, tool_targets)
        except Exception:
            self.tool_prob_model = None

        step_rows = [row for row in rows if row.get("remaining_steps") is not None]
        turn_rows = [row for row in rows if row.get("remaining_turns") is not None]
        try:
            if len(step_rows) >= MIN_GBM_ROWS:
                self.remaining_steps_model = _fit_regressor(
                    [feature_row(row, self.maps) for row in step_rows],
                    [float(row["remaining_steps"]) for row in step_rows],
                    log_target=True,
                )
            if len(turn_rows) >= MIN_GBM_ROWS:
                self.remaining_turns_model = _fit_regressor(
                    [feature_row(row, self.maps) for row in turn_rows],
                    [float(row["remaining_turns"]) for row in turn_rows],
                    log_target=True,
                )
        except Exception:
            self.remaining_steps_model = None
            self.remaining_turns_model = None
        self.fitted = True
        return self

    def predict(
        self,
        row: dict,
        tool_row: dict | None = None,
        next_output_tokens: float | None = None,
    ) -> dict:
        estimate = super().predict(row, tool_row)
        features = feature_row(row, self.maps)
        if (
            tool_row is None
            and not row.get("had_tool_call")
            and self.tool_prob_model is not None
        ):
            estimate["p_tool"] = float(
                self.tool_prob_model.predict_proba([features])[0][1]
            )
        remaining_steps = None
        remaining_turns = None
        if self.remaining_steps_model is not None:
            remaining_steps = _predict_one(self.remaining_steps_model, features)
        if self.remaining_turns_model is not None:
            remaining_turns = _predict_one(self.remaining_turns_model, features)
        output = next_output_tokens
        if output is None:
            output = estimate.get("output_length")
        remaining_tokens = None
        if remaining_steps is not None and output is not None:
            remaining_tokens = remaining_steps * float(output)
        estimate.update(
            {
                "remaining_turns": remaining_turns,
                "remaining_turns_source": (
                    None if remaining_turns is None else "observe_estimator"
                ),
                "remaining_steps": remaining_steps,
                "remaining_steps_source": (
                    None if remaining_steps is None else "observe_estimator"
                ),
                "remaining_tokens": remaining_tokens,
                "remaining_tokens_source": (
                    None if remaining_tokens is None else "derived"
                ),
            }
        )
        gap = estimate.get("llm_ms")
        if gap is not None:
            gap = float(gap)
            if (
                estimate.get("tool_ms") is not None
                and float(estimate.get("p_tool") or 0) >= 0.5
            ):
                gap += float(estimate["tool_ms"])
        estimate["return_gap_ms"] = gap
        return estimate

    def export_model(self) -> dict:
        if not self.fitted:
            raise RuntimeError("ForecastEstimator is not fitted")
        heads = {}
        if self.length_model is not None:
            heads[HEAD_NEXT_OUTPUT] = export_hist_head(
                self.length_model, log_target=True
            )
        if self.llm_time_model is not None:
            heads[HEAD_NEXT_LLM_MS] = export_hist_head(
                self.llm_time_model, log_target=True
            )
        if self.tool_prob_model is not None:
            heads[HEAD_NEXT_TOOL] = export_hist_head(
                self.tool_prob_model, classifier=True
            )
        if self.remaining_steps_model is not None:
            heads[HEAD_REMAINING_STEPS] = export_hist_head(
                self.remaining_steps_model, log_target=True
            )
        if self.remaining_turns_model is not None:
            heads[HEAD_REMAINING_TURNS] = export_hist_head(
                self.remaining_turns_model, log_target=True
            )
        return {
            "version": 1,
            "kind": "histgbm_forecast",
            "cat_fields": list(CAT_FIELDS),
            "num_fields": list(NUM_FIELDS),
            "maps": self.maps or encode_maps([]),
            "heads": heads,
        }

    def save_model(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.export_model(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def score_exported_head(head: dict, features: list[float]) -> float:
    """Score one exported HistGBM head. Used by tests to match Go inference."""
    bins = []
    missing = int(head.get("missing_bin") or 255)
    for index, value in enumerate(features):
        thresholds = head["bin_thresholds"][index]
        if value is None or (isinstance(value, float) and math.isnan(value)):
            bins.append(missing)
            continue
        lo = 0
        hi = len(thresholds)
        while lo < hi:
            mid = (lo + hi) // 2
            if value <= thresholds[mid]:
                hi = mid
            else:
                lo = mid + 1
        bins.append(lo)
    raw = float(head["baseline"])
    for tree in head["trees"]:
        node = tree[0]
        index = 0
        while not node["leaf"]:
            bin_value = bins[node["feature"]]
            if bin_value == missing:
                go_left = node["missing_left"]
            else:
                go_left = bin_value <= node["bin_threshold"]
            index = node["left"] if go_left else node["right"]
            node = tree[index]
        raw += float(node["value"])
    if head.get("classifier"):
        return 1.0 / (1.0 + math.exp(-raw))
    if head.get("log_target"):
        return max(0.0, math.expm1(raw))
    return max(0.0, raw)

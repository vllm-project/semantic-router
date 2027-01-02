"""Independent LLM estimate module.

The estimator only predicts. It does not select models, admit requests, or
collect harness traces. Callers supply normalized request and label records.
"""

from cli.estimate.behavior import ForecastEstimator
from cli.estimate.catalog import catalog, spec_by_name
from cli.estimate.export import export_observe
from cli.estimate.labels import (
    labels_from_plugin_batch,
    labels_from_replay_record,
    tool_features_from_replay_record,
)
from cli.estimate.predictor import ObserveEstimator
from cli.estimate.remaining import remaining_labels_from_replay

__all__ = [
    "ForecastEstimator",
    "ObserveEstimator",
    "catalog",
    "export_observe",
    "labels_from_plugin_batch",
    "labels_from_replay_record",
    "remaining_labels_from_replay",
    "spec_by_name",
    "tool_features_from_replay_record",
]

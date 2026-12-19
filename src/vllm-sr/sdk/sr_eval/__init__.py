"""Application tracing for Eval for Routing. Installation alone never records content."""

import atexit
import os
from types import SimpleNamespace

from .capture import Capture, wrap
from .exporter import Exporter

_state = SimpleNamespace(capture=None)


def init(
    *,
    endpoint=None,
    token=None,
    capture_content=False,
    sample_rate=1.0,
    redactor=None,
    tags=None,
    queue_capacity=1000,
    batch_size=50,
    timeout=5,
):
    """Initialize once before wrapping clients. Use an ingest-only project token.

    Content capture is opt-in. A redactor receives a detached JSON event and must
    return the sanitized event; failures drop capture without affecting inference.
    """
    if _state.capture is not None:
        raise RuntimeError(
            "sr_eval is already initialized; close() before reinitializing"
        )
    if type(capture_content) is not bool or (
        redactor is not None and not callable(redactor)
    ):
        raise ValueError("capture_content must be boolean; redactor must be callable")
    if type(sample_rate) not in (int, float) or not 0 <= sample_rate <= 1:
        raise ValueError("sample_rate must be between 0 and 1")
    exporter = Exporter(
        endpoint or os.environ.get("SR_EVAL_ENDPOINT", "http://127.0.0.1:8090"),
        token or os.environ.get("SR_EVAL_TOKEN"),
        capacity=queue_capacity,
        batch_size=batch_size,
        timeout=timeout,
    )
    _state.capture = Capture(exporter, capture_content, redactor, tags, sample_rate)
    return exporter


def wrap_openai(client):
    """Wrap sync/async client.chat.completions.create, including streamed responses."""
    if _state.capture is None:
        raise RuntimeError("Call sr_eval.init() before wrap_openai()")
    return wrap(client, _state.capture)


def status():
    return (
        _state.capture.exporter.status() if _state.capture else {"initialized": False}
    )


def flush(timeout=10):
    """Wait for pending attempts, returning False when timeout expires."""
    return _state.capture.exporter.flush(timeout) if _state.capture else True


def close(timeout=10):
    capture, _state.capture = _state.capture, None
    return capture.exporter.close(timeout) if capture else True


atexit.register(close, timeout=2)

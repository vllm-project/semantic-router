"""Route one Hermes child using the public System One decisions API."""

import http.client
import ipaddress
import json
from collections.abc import Mapping
from dataclasses import dataclass
from http import HTTPStatus
from urllib.parse import urlsplit

DEFAULT_TIER = "strong"
DEFAULT_CONFIDENCE = 0.5
_ENDPOINT = "http://127.0.0.1:8100/v1/decisions"
_MAX_REPLY = 64 * 1024
_MAX_TIMEOUT = 30
_DIFFICULTY = {
    "type": "choice",
    "instructions": "Can the answer be read directly, or must it be worked out?",
    "criteria": {
        "light": "A direct lookup or transformation of supplied data, including several fields.",
        "strong": "Reasoning is required, such as predicting program output, debugging or designing a solution.",
    },
    "require_full_input": True,
}


def _probability(value):
    return type(value) in (float, int) and 0 <= value <= 1


def _name(value):
    return (
        isinstance(value, str)
        and bool(value)
        and value.isprintable()
        and value.strip() == value
    )


def validate(settings):
    """Check the saved routes locally and return the parsed decision endpoint."""
    if not isinstance(settings, Mapping):
        raise ValueError("Expected a mapping in delegation.backends.vsr")
    if settings.keys() - {
        "endpoint",
        "decision_model",
        "light",
        "strong",
        "default",
        "min_confidence",
        "timeout_seconds",
    }:
        raise ValueError("Unknown option in delegation.backends.vsr")
    for tier in _DIFFICULTY["criteria"]:
        spec = settings.get(tier)
        if (
            not isinstance(spec, Mapping)
            or "model" not in spec
            or spec.keys() - {"model", "provider", "reasoning_effort"}
            or not all(_name(v) for v in spec.values())
        ):
            raise ValueError(
                f"vsr.{tier} needs a model and accepts only provider and reasoning_effort alongside it"
            )
    if settings.get("default", DEFAULT_TIER) not in ("light", "strong"):
        raise ValueError("vsr.default must be light or strong")
    if not _probability(settings.get("min_confidence", DEFAULT_CONFIDENCE)):
        raise ValueError("vsr.min_confidence must be between 0 and 1")
    timeout = settings.get("timeout_seconds", 2)
    if type(timeout) not in (int, float) or not 0 < timeout <= _MAX_TIMEOUT:
        raise ValueError(
            f"vsr.timeout_seconds must be positive and at most {_MAX_TIMEOUT}"
        )
    model = settings.get("decision_model")
    if model is not None and not _name(model):
        raise ValueError("vsr.decision_model must be a model name")
    return _endpoint(settings.get("endpoint", _ENDPOINT))


def _endpoint(url):
    if not _name(url) or not url.isascii() or " " in url:
        raise ValueError("Invalid vsr.endpoint")
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        raise ValueError("Invalid vsr.endpoint") from None
    if (
        parsed.scheme not in ("http", "https")
        or not host
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
        or not parsed.path.endswith("/v1/decisions")
        or port == 0
    ):
        raise ValueError(
            "vsr.endpoint must be a decisions URL without credentials or query"
        )
    if parsed.scheme == "http" and host != "localhost":
        try:
            local = ipaddress.ip_address(host).is_loopback
        except ValueError:
            local = False
        if not local:
            raise ValueError("Use HTTPS for a non-loopback vsr.endpoint")
    return parsed


def _ask(endpoint, goal, settings):
    body = {"state": goal, "questions": {"difficulty": _DIFFICULTY}}
    if settings.get("decision_model"):
        body["model"] = settings["decision_model"]
    # Never follow a redirect or forward the goal to a proxy from the environment.
    client = (
        http.client.HTTPSConnection
        if endpoint.scheme == "https"
        else http.client.HTTPConnection
    )
    # urlsplit removes IPv6 brackets. Without an explicit port http.client
    # would parse the last component of ::1 as the port.
    conn = client(
        endpoint.hostname,
        endpoint.port or client.default_port,
        timeout=settings.get("timeout_seconds", 2),
    )
    try:
        conn.request(
            "POST",
            endpoint.path,
            json.dumps(body),
            {"Content-Type": "application/json"},
        )
        with conn.getresponse() as response:
            if response.status != HTTPStatus.OK:
                return None, None, f"HTTP {response.status}"
            raw = response.read(_MAX_REPLY + 1)
    except TimeoutError:
        return None, None, "timeout"
    except (OSError, http.client.HTTPException, ValueError, OverflowError):
        return None, None, "unavailable"
    finally:
        conn.close()

    try:
        if len(raw) <= _MAX_REPLY:
            answer = json.loads(raw)["answers"]["difficulty"]
            if isinstance(answer, dict) and answer.get("error") == "deadline_exceeded":
                return None, None, "decision deadline"
            choice, confidence = answer["choice"], answer["confidence"]
            if (
                answer.get("type") == "choice"
                and answer.get("input_coverage") == "complete"
                and "error" not in answer
                and choice in ("light", "strong")
                and _probability(confidence)
            ):
                return choice, confidence, ""
    except (ValueError, TypeError, KeyError, RecursionError):
        pass
    return None, None, "invalid answer"


@dataclass(frozen=True)
class Decision:
    """A valid answer can still fall below the configured threshold."""

    tier: str
    choice: str | None
    confidence: float | None
    reason: str


def decide(goal, settings):
    """Use one policy for previews and actual child routes."""
    endpoint = validate(settings)
    if not isinstance(goal, str) or not goal.strip():
        return Decision(
            settings.get("default", DEFAULT_TIER), None, None, "missing goal"
        )
    choice, confidence, reason = _ask(endpoint, goal, settings)
    if confidence is not None and confidence < settings.get(
        "min_confidence", DEFAULT_CONFIDENCE
    ):
        reason = "low confidence"
    tier = settings.get("default", DEFAULT_TIER) if reason else choice
    return Decision(tier, choice, confidence, reason)


def route(task, settings):
    """Produce a fresh route. Only local config determines the child model."""
    decision = decide(task.get("goal"), settings)
    spec = settings[decision.tier]
    label = f"{decision.tier} -> {spec['model']}"
    if decision.reason:
        label += f" (default, {decision.reason})"
    return {**spec, "label": label}

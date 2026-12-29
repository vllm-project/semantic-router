"""Route one Hermes child using the public System One decisions API."""

import http.client
import ipaddress
import json
from collections.abc import Mapping
from http import HTTPStatus
from urllib.parse import urlsplit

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


def _validate(settings):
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
    if settings.get("default", "strong") not in ("light", "strong"):
        raise ValueError("vsr.default must be light or strong")
    if not _probability(settings.get("min_confidence", 0.5)):
        raise ValueError("vsr.min_confidence must be between 0 and 1")
    timeout = settings.get("timeout_seconds", 2)
    if type(timeout) not in (int, float) or not 0 < timeout <= _MAX_TIMEOUT:
        raise ValueError(
            f"vsr.timeout_seconds must be positive and at most {_MAX_TIMEOUT}"
        )
    model = settings.get("decision_model")
    if model is not None and not _name(model):
        raise ValueError("vsr.decision_model must be a model name")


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
                return None, f"HTTP {response.status}"
            raw = response.read(_MAX_REPLY + 1)
    except TimeoutError:
        return None, "timeout"
    except (OSError, http.client.HTTPException, ValueError, OverflowError):
        return None, "unavailable"
    finally:
        conn.close()

    try:
        if len(raw) <= _MAX_REPLY:
            answer = json.loads(raw)["answers"]["difficulty"]
            if isinstance(answer, dict) and answer.get("error") == "deadline_exceeded":
                return None, "decision deadline"
            choice, confidence = answer["choice"], answer["confidence"]
            if (
                answer.get("type") == "choice"
                and answer.get("input_coverage") == "complete"
                and "error" not in answer
                and choice in ("light", "strong")
                and _probability(confidence)
            ):
                if confidence < settings.get("min_confidence", 0.5):
                    return None, "low confidence"
                return choice, ""
    except (ValueError, TypeError, KeyError, RecursionError):
        pass
    return None, "invalid answer"


def route(task, settings):
    """Produce a fresh route. Only local config determines the child model."""
    _validate(settings)
    endpoint = _endpoint(settings.get("endpoint", _ENDPOINT))
    goal = task.get("goal")
    if isinstance(goal, str) and goal.strip():
        choice, reason = _ask(endpoint, goal, settings)
    else:
        choice, reason = None, "missing goal"
    tier = choice or settings.get("default", "strong")
    spec = settings[tier]
    label = f"{tier} -> {spec['model']}"
    if reason:
        label += f" (default, {reason})"
    return {**spec, "label": label}

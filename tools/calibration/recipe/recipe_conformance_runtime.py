"""Runtime bindings needed by live Recipe conformance."""

from __future__ import annotations

import copy
import math
import re
import time
from collections.abc import Callable
from dataclasses import replace
from http import HTTPStatus
from http.client import HTTPException
from typing import Any

from router_calibration_http import http_json, normalize_router_url
from router_calibration_support import resolve_evaluation_settings

RUNTIME_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
DEFAULT_READY_ROLES = frozenset({"viewer", "operator", "admin"})

# A completed CPU forward can outlive the runtime's default watchdog.
# Allow a few watchdog and Router health polls to republish the served card.
FORWARD_WATCHDOG_SECONDS = 300
RECOVERY_TIMEOUT_SECONDS = 5.0
RECOVERY_POLL_SECONDS = 0.25


def preview_recovery_check(
    router_url: str, config: dict[str, Any]
) -> Callable[[dict[str, Any]], bool] | None:
    """Guard the next serial Preview using the Router's decision deployment."""
    catalog = _mapping(_mapping(config.get("global")).get("model_catalog"))
    decision = _mapping(_mapping(catalog.get("system")).get("decision_model"))
    name = decision.get("deployment")
    if not isinstance(name, str) or not name:
        return None
    deployment = _mapping(_mapping(catalog.get("deployments")).get(name))
    if (
        deployment.get("provider") != "model_runtime"
        or deployment.get("device") != "cpu"
        or deployment.get("endpoint")
    ):
        return None
    url = f"{normalize_router_url(router_url)}/api/v1/inventory/model-runtime"

    def check(previous: dict[str, Any]) -> bool:
        if (
            previous.get("error")
            or previous["latency_ms"] < FORWARD_WATCHDOG_SECONDS * 1000
        ):
            return True
        start = time.monotonic()
        status = _wait_for_deployment(url, name, start + RECOVERY_TIMEOUT_SECONDS)
        previous["runtime_recovery"] = {
            "deployment": name,
            "status": status,
            "wait_ms": round((time.monotonic() - start) * 1000, 3),
        }
        return status != "timeout"

    return check


def _wait_for_deployment(url: str, name: str, deadline: float) -> str:
    unavailable = False
    while (remaining := deadline - time.monotonic()) > 0:
        ready = _deployment_ready(url, name, min(1.0, remaining))
        # Inventory requires config.read, which a Preview token may lack.
        # Keep it optional, but once we observe unavailability only an
        # explicit ready flag can confirm that the Router has recovered.
        if ready is None and not unavailable:
            return "unverified"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if ready is True:
            return "ready"
        unavailable = True
        time.sleep(min(RECOVERY_POLL_SECONDS, remaining))
    return "timeout"


def _deployment_ready(url: str, name: str, timeout: float) -> bool | None:
    try:
        status, body = http_json("GET", url, timeout_seconds=timeout)
    except (RuntimeError, OSError, HTTPException, UnicodeDecodeError):
        return None
    if status == HTTPStatus.OK:
        for deployment in _sequence(_mapping(body).get("deployments")):
            if _mapping(deployment).get("name") == name:
                ready = deployment.get("ready")
                return ready if isinstance(ready, bool) else None
    return None


def bind_runtime_entrypoints(config: dict[str, Any], probes: list) -> list:
    """Supply deployment entrypoints to portable, otherwise unmodified probes."""
    names = {
        entrypoint["recipe"]: entrypoint["model_names"][0]
        for entrypoint in config.get("entrypoints", [])
    }
    return [
        (
            replace(probe, model=names[probe.expected_recipe])
            if not probe.model and probe.expected_recipe in names
            else probe
        )
        for probe in probes
    ]


def with_runtime_preview_budget(config: dict, manifest: dict) -> dict:
    """Apply a declared probe budget only to an omitted disposable Preview limit."""
    settings = resolve_evaluation_settings(manifest)
    prepared = copy.deepcopy(config)
    if "request_timeout_seconds" not in manifest.get("evaluation", {}):
        return prepared
    preview = (
        prepared.setdefault("global", {})
        .setdefault("services", {})
        .setdefault("api", {})
        .setdefault("routing_preview", {})
    )
    # The API takes integer seconds. Never extend the manifest's client budget.
    preview.setdefault(
        "request_timeout_seconds", math.floor(settings.request_timeout_seconds)
    )
    return prepared


def management_auth_bindings(config: dict[str, Any]) -> list[tuple[str, bool]]:
    """Return configured bearer env names and identify a readiness credential."""

    management = _mapping(
        _mapping(_mapping(config.get("global")).get("services")).get("management_api")
    )
    auth = _mapping(management.get("auth"))
    mode = str(auth.get("mode") or "disabled").strip()
    if mode == "disabled":
        return []
    if mode != "bearer":
        raise ValueError("management API auth mode must be disabled or bearer")

    roles = _mapping(auth.get("roles"))
    bindings: list[tuple[str, bool]] = []
    for raw_token in _sequence(auth.get("tokens")):
        token = _mapping(raw_token)
        env_name = str(token.get("env") or "").strip()
        role = str(token.get("role") or "").strip()
        if not RUNTIME_ENV_NAME.fullmatch(env_name):
            raise ValueError("management API auth token env name is invalid")
        if not role:
            raise ValueError("management API auth token role is invalid")
        permissions = roles.get(role, [])
        if roles and not isinstance(permissions, list):
            raise ValueError("management API auth role permissions must be a list")
        can_read_ready = (
            role in DEFAULT_READY_ROLES
            if not roles
            else any(
                isinstance(permission, str) and permission in {"ready.read", "*"}
                for permission in permissions
            )
        )
        bindings.append((env_name, can_read_ready))

    if not any(can_read_ready for _env_name, can_read_ready in bindings):
        raise ValueError(
            "management API bearer auth requires a token with ready.read permission"
        )
    return bindings


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _sequence(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []

"""HTTP helpers for ``vllm-sr request chat``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import requests

from cli.deployment_backend import DEFAULT_TARGET, resolve_target
from cli.runtime_stack import resolve_runtime_stack
from cli.utils import load_config

DEFAULT_CHAT_MODEL = "vllm-sr/auto"
CHAT_COMPLETIONS_PATH = "/v1/chat/completions"


def normalize_base_url(url: str) -> str:
    """Return base URL without trailing slash."""
    return url.rstrip("/")


def _first_listener(config_path: str) -> dict[str, Any]:
    """The config's first listener, the one a local URL is derived from."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Config file not found: {config_path}. "
            "Use --config or --base-url to target the router."
        )
    user_config = load_config(str(path)) or {}
    listeners = user_config.get("listeners") or []
    if not listeners:
        raise ValueError(
            f"No listeners configured in {config_path}; cannot derive local API URL."
        )
    first = listeners[0]
    if not isinstance(first, dict):
        raise ValueError("First listener entry must be a mapping.")
    return first


def _listener_host_port(listener: dict[str, Any]) -> tuple[str, int]:
    raw_port = listener.get("port")
    if not isinstance(raw_port, int):
        raise ValueError(
            "First listener must declare an integer 'port' to derive the public URL."
        )
    stack_layout = resolve_runtime_stack()
    host_port = raw_port + stack_layout.port_offset
    return "localhost", host_port


def resolve_listener_host_port(config_path: str) -> tuple[str, int]:
    """Resolve host port for the first listener (Docker / local Envoy mapping)."""
    return _listener_host_port(_first_listener(config_path))


def resolve_chat_base_url(
    *,
    config_path: str,
    target: str | None,
    base_url: str | None = None,
) -> str:
    """Resolve the HTTP base URL for chat completions (no trailing slash)."""
    if base_url:
        return normalize_base_url(base_url)

    resolved_target = resolve_target(target)
    if resolved_target != DEFAULT_TARGET:
        raise ValueError(
            "Non-Docker targets are not yet supported by `vllm-sr request chat`. "
            "Use `curl` or another HTTP client to reach the routed endpoint."
        )
    listener = _first_listener(config_path)
    host, port = _listener_host_port(listener)
    # A listener with tls serves only TLS; plain HTTP to it is answered 400.
    scheme = "https" if listener.get("tls") else "http"
    return normalize_base_url(f"{scheme}://{host}:{port}")


def build_chat_payload(
    *,
    model: str,
    user_text: str,
    system_text: str | None,
    temperature: float | None,
) -> dict[str, Any]:
    messages: list[dict[str, str]] = []
    if system_text:
        messages.append({"role": "system", "content": system_text})
    messages.append({"role": "user", "content": user_text})
    payload: dict[str, Any] = {"model": model, "messages": messages}
    if temperature is not None:
        payload["temperature"] = temperature
    return payload


def chat_completions_url(base: str) -> str:
    """Resolve a chat-completions URL from an origin or OpenAI ``/v1`` root."""

    normalized = normalize_base_url(base)
    if normalized.endswith(CHAT_COMPLETIONS_PATH):
        return normalized
    if normalized.endswith("/v1"):
        return normalized + "/chat/completions"
    return normalized + CHAT_COMPLETIONS_PATH


def extract_assistant_text(data: dict[str, Any]) -> str:
    """Best-effort extraction of assistant text from an OpenAI-style JSON body."""
    err = data.get("error")
    if isinstance(err, dict):
        msg = err.get("message", json.dumps(err))
        raise ValueError(f"API error: {msg}")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError(
            "Response contained no choices; raw response was not a chat result."
        )
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(msg, dict):
        raise ValueError("Malformed chat completion: missing message object.")
    content = msg.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if part.get("type") == "text" and "text" in part:
                    parts.append(str(part.get("text", "")))
                elif "text" in part:
                    parts.append(str(part["text"]))
        return "".join(parts)
    return str(content)


def post_chat_completions(
    *,
    url: str,
    payload: dict[str, Any],
    timeout: float,
    api_key: str | None = None,
) -> requests.Response:
    # An explicit auth handler takes precedence over Requests' netrc lookup.
    def bearer_auth(request: requests.PreparedRequest) -> requests.PreparedRequest:
        request.headers["Authorization"] = f"Bearer {api_key}"
        return request

    return requests.post(
        url,
        headers={"Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
        auth=bearer_auth if api_key is not None else None,
    )

"""HTTP probes used by readiness, measurement, and quality stages."""

from __future__ import annotations

import time
from typing import Any

import requests

from cli.chat_client import chat_completions_url, extract_assistant_text


def wait_http_ok(url: str, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            response = requests.get(url, timeout=1)
            if response.ok:
                return True
        except requests.RequestException:
            pass
        time.sleep(0.1)
    return False


def get_ok(url: str, timeout: float = 2) -> bool:
    try:
        return requests.get(url, timeout=timeout).ok
    except requests.RequestException:
        return False


def chat_once(
    inference_url: str,
    payload: dict[str, Any],
    timeout: float,
) -> tuple[bool, float, str]:
    started = time.monotonic()
    try:
        response = requests.post(
            chat_completions_url(inference_url),
            json=payload,
            timeout=timeout,
        )
        latency_ms = (time.monotonic() - started) * 1000
        if not response.ok:
            return False, latency_ms, ""
        text = extract_assistant_text(response.json())
        return True, latency_ms, text
    except (requests.RequestException, ValueError):
        latency_ms = (time.monotonic() - started) * 1000
        return False, latency_ms, ""

"""A chat client that goes through the router itself.

RSI's own language-model calls (a judge, a code-writing agent) are ordinary
requests to the local router under a dedicated model alias, so the router picks
the model, the call is billed and recorded like any other, and the outcome of
the work it served can be fed back as that call's result signal.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable
from typing import Any

ALIAS = "vllm-sr/rsi-internal"


class RouterLLM:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8899",
        *,
        model: str = ALIAS,
        api_key: str | None = None,
        timeout: float = 120.0,
        transport: (
            Callable[[dict[str, Any]], tuple[dict[str, Any], dict[str, str]]] | None
        ) = None,
    ) -> None:
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model, self.timeout = model, timeout
        self._key = api_key or os.environ.get("RSI_ROUTER_API_KEY", "")
        self._transport = transport
        self.calls = 0
        self.last_replay_id: str | None = None
        self.last_model: str | None = None

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if self._transport:
            js, headers = self._transport(body)
        else:
            req = urllib.request.Request(
                self.url,
                data=json.dumps(body).encode(),
                headers={
                    "content-type": "application/json",
                    **({"authorization": f"Bearer {self._key}"} if self._key else {}),
                },
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                js, headers = json.loads(r.read().decode()), {
                    k.lower(): v for k, v in r.headers.items()
                }
        self.calls += 1
        self.last_replay_id = headers.get("x-vsr-replay-id")
        self.last_model = headers.get("x-vsr-selected-model")
        return js["choices"][0]["message"]["content"] or ""

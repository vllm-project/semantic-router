"""System One clients: the hosted d3 API, a disk cache, and test doubles.

The API key is read only from the environment (``VLLM_SR_API_KEY``). It is never
written to disk, logged, or put in a cache key.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping

DEFAULT_URL = "https://app.vllm-sr.ai/v1/systemone"
DEFAULT_MODEL = "vllm-sr/d3-flash"


class D3Error(RuntimeError):
    pass


class D3Client:
    """Ask System One questions about one state; answers are cached on disk."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        url: str | None = None,
        api_key: str | None = None,
        cache_dir: str | Path | None = None,
        timeout: float = 60.0,
        retries: int = 5,
    ) -> None:
        self.model = model
        self.url = url or os.environ.get("VLLM_SR_URL", DEFAULT_URL)
        self._key = api_key or os.environ.get("VLLM_SR_API_KEY", "")
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout, self.retries = timeout, retries
        self.calls = 0
        self.cache_hits = 0

    def available(self) -> bool:
        return bool(self._key)

    def _cache_path(self, body: Mapping[str, Any]) -> Path | None:
        if not self.cache_dir:
            return None
        raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        return self.cache_dir / (hashlib.sha256(raw).hexdigest() + ".json")

    def ask(self, state: str, questions: Mapping[str, Any]) -> dict[str, Any]:
        """Return ``{question name: answer}`` (the ``answers`` of the response)."""
        body = {"model": self.model, "state": state, "questions": dict(questions)}
        cp = self._cache_path(body)
        if cp is not None and cp.exists():
            self.cache_hits += 1
            return json.loads(cp.read_text())
        if not self._key:
            raise D3Error("VLLM_SR_API_KEY is not set")
        data = json.dumps(body).encode()
        last: Exception | None = None
        for attempt in range(self.retries):
            req = urllib.request.Request(
                self.url,
                data=data,
                headers={
                    "content-type": "application/json",
                    "authorization": f"Bearer {self._key}",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    answers = json.loads(r.read())["answers"]
                self.calls += 1
                if cp is not None:
                    fd, tmp = tempfile.mkstemp(dir=self.cache_dir)
                    with os.fdopen(fd, "w") as f:
                        json.dump(answers, f)
                    os.replace(tmp, cp)
                return answers
            except urllib.error.HTTPError as e:
                last = e
                if e.code not in (429, 500, 502, 503, 504):
                    detail = e.read()[:300].decode("utf-8", "replace")
                    raise D3Error(f"HTTP {e.code}: {detail}") from None
                time.sleep(min(2.0**attempt, 20.0) + random.random())
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = e
                time.sleep(min(2.0**attempt, 20.0) + random.random())
        raise D3Error(f"d3 request failed after {self.retries} tries: {last}")


class RandomClient:
    """Ablation control: same questions, answers carry no information."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.calls = 0
        self.cache_hits = 0
        self.model = "random"

    def available(self) -> bool:
        return True

    def ask(self, state: str, questions: Mapping[str, Any]) -> dict[str, Any]:
        self.calls += 1
        out: dict[str, Any] = {}
        for name, q in questions.items():
            if q["type"] == "noul":
                out[name] = {"type": "noul", "noul": self.rng.random()}
            else:
                keys = [c["key"] for c in q["choices"]]
                w = [self.rng.random() + 1e-3 for _ in keys]
                tot = sum(w)
                pr = {k: x / tot for k, x in zip(keys, w)}
                out[name] = {
                    "type": "choice",
                    "choice": max(pr, key=pr.get),  # type: ignore[arg-type]
                    "probabilities": pr,
                }
        return out


class ScriptedClient:
    """Test double: answers come from ``fn(state, questions) -> answers``."""

    def __init__(self, fn) -> None:
        self.fn = fn
        self.calls = 0
        self.cache_hits = 0
        self.model = "scripted"

    def available(self) -> bool:
        return True

    def ask(self, state: str, questions: Mapping[str, Any]) -> dict[str, Any]:
        self.calls += 1
        return self.fn(state, questions)


class NullClient:
    """Ablation control: no judgment at all (BO and evolution run alone)."""

    def __init__(self) -> None:
        self.calls = 0
        self.cache_hits = 0
        self.model = "none"

    def available(self) -> bool:
        return True

    def ask(self, state: str, questions: Mapping[str, Any]) -> dict[str, Any]:
        return {}

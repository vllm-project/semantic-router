"""Decision clients: hosted System One, a local System One model, chat LLMs, and test doubles.

The API key is read only from the environment (``VLLM_SR_API_KEY``). It is never
written to disk, logged, or put in a cache key.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

DEFAULT_URL = "https://app.vllm-sr.ai/v1/systemone"
DEFAULT_MODEL = "vllm-sr/d3-flash"
DEFAULT_ROUTER_URL = "http://127.0.0.1:8899"
DEFAULT_SYSTEMONE_PATH = "/v1/systemone"


@runtime_checkable
class DecisionClient(Protocol):
    """Minimal contract shared by System One models and chat-LLM decision models."""

    model: str
    calls: int
    cache_hits: int

    def available(self) -> bool: ...

    def ask(self, state: str, questions: Mapping[str, Any]) -> dict[str, Any]: ...


def load_d3_api_key() -> str:
    """Load hosted d3 API key from ``VLLM_SR_API_KEY`` or ``VLLM_SR_API_KEY_FILE``."""
    env = os.environ.get("VLLM_SR_API_KEY", "").strip()
    if env:
        return env
    key_file_env = os.environ.get("VLLM_SR_API_KEY_FILE", "").strip()
    if key_file_env:
        key_file = Path(key_file_env)
        if key_file.exists():
            try:
                return key_file.read_text(encoding="utf-8").strip()
            except OSError:
                return ""
    return ""


class D3Error(RuntimeError):
    pass


def systemone_url(url: str | None = None, router_url: str | None = None) -> str:
    """Resolve a System One endpoint from an explicit URL or a router base URL."""
    raw = (url or "").strip()
    if raw:
        trimmed = raw.rstrip("/")
        if trimmed.endswith(DEFAULT_SYSTEMONE_PATH):
            return trimmed
        if trimmed.endswith("/v1"):
            return trimmed + "/systemone"
        if "://" in trimmed:
            return trimmed + DEFAULT_SYSTEMONE_PATH
        return trimmed
    base = (router_url or DEFAULT_ROUTER_URL).rstrip("/")
    if base.endswith(DEFAULT_SYSTEMONE_PATH):
        return base
    if base.endswith("/v1"):
        return base + "/systemone"
    return base + DEFAULT_SYSTEMONE_PATH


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
        self._key = api_key if api_key is not None else load_d3_api_key()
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
        raise D3Error(f"System One request failed after {self.retries} tries: {last}")


class LocalSystemOneClient(D3Client):
    """Ask whichever System One model the local router or runtime is serving.

    Vela, MOBIUS, d3, and later decision families share this endpoint. The
    client does not assume a hosted key or a d3 package layout.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        url: str | None = None,
        router_url: str | None = None,
        cache_dir: str | Path | None = None,
        timeout: float = 60.0,
        retries: int = 3,
    ) -> None:
        super().__init__(
            model=model or "primary",
            url=systemone_url(url, router_url),
            api_key="local",
            cache_dir=cache_dir,
            timeout=timeout,
            retries=retries,
        )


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


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from raw or markdown-fenced LLM output."""
    s = (text or "").strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    lo, hi = s.find("{"), s.rfind("}")
    if lo != -1 and hi > lo:
        try:
            obj = json.loads(s[lo : hi + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    raise D3Error(f"decision LLM did not return valid JSON: {s[:200]}")


def _normalize_llm_answers(
    raw: Mapping[str, Any], questions: Mapping[str, Any]
) -> dict[str, Any]:
    """Convert structured LLM JSON into the standard System One ``answers`` format."""
    out: dict[str, Any] = {}
    for name, q in questions.items():
        if name not in raw:
            continue
        val = raw[name]
        qtype = q.get("type")
        if qtype == "noul":
            score = val.get("noul", val.get("score")) if isinstance(val, dict) else val
            try:
                f = max(0.0, min(1.0, float(score)))
            except (TypeError, ValueError):
                continue
            out[name] = {"type": "noul", "noul": f}
            continue

        keys = [str(c["key"]) for c in (q.get("choices") or []) if "key" in c]
        if not keys:
            continue
        chosen: str | None = None
        conf = 0.75
        probs: dict[str, float] = {}
        if isinstance(val, dict):
            raw_probs = val.get("probabilities")
            if isinstance(raw_probs, dict):
                for k, p in raw_probs.items():
                    ks = str(k)
                    if ks in keys:
                        with contextlib.suppress(TypeError, ValueError):
                            probs[ks] = max(0.0, float(p))
            c_raw = val.get("choice", val.get("key", val.get("answer")))
            if c_raw is not None and str(c_raw) in keys:
                chosen = str(c_raw)
            if "confidence" in val:
                with contextlib.suppress(TypeError, ValueError):
                    conf = max(0.05, min(0.99, float(val["confidence"])))
        elif val is not None and str(val) in keys:
            chosen = str(val)

        if probs:
            tot = sum(probs.values())
            if tot > 0:
                probs = {k: v / tot for k, v in probs.items()}
                if chosen is None:
                    chosen = max(probs, key=probs.get)  # type: ignore[arg-type]
                conf = probs.get(chosen, conf)
        if chosen is None:
            continue
        if not probs:
            rem = (1.0 - conf) / max(len(keys) - 1, 1)
            probs = {k: (conf if k == chosen else rem) for k in keys}
        out[name] = {
            "type": "choice",
            "choice": chosen,
            "confidence": conf,
            "probabilities": probs,
        }
    return out


class LLMDecisionClient:
    """Adapter that lets any OpenAI-compatible chat model act as a DecisionClient.

    Reuses ``feedback.llm.RouterLLM`` so RSI can swap ``vllm-sr/d3-flash`` for
    the local router's ``vllm-sr/rsi-internal`` alias or any external chat LLM.
    """

    def __init__(
        self,
        llm: Any | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        cache_dir: str | Path | None = None,
        timeout: float = 60.0,
        max_tokens: int = 512,
    ) -> None:
        if llm is None:
            from recipe_lab.rsi.feedback.llm import ALIAS, RouterLLM

            llm = RouterLLM(
                base_url=base_url or "http://127.0.0.1:8899",
                model=model or ALIAS,
                api_key=api_key,
                timeout=timeout,
            )
        self.llm = llm
        self.model = str(getattr(llm, "model", model or "chat-llm"))
        self.max_tokens = max_tokens
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.cache_hits = 0

    def available(self) -> bool:
        return self.llm is not None

    def _cache_path(self, body: Mapping[str, Any]) -> Path | None:
        if not self.cache_dir:
            return None
        raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        return self.cache_dir / (hashlib.sha256(raw).hexdigest() + ".json")

    def ask(self, state: str, questions: Mapping[str, Any]) -> dict[str, Any]:
        body = {"model": self.model, "state": state, "questions": dict(questions)}
        cp = self._cache_path(body)
        if cp is not None and cp.exists():
            self.cache_hits += 1
            return json.loads(cp.read_text(encoding="utf-8"))

        q_spec: dict[str, Any] = {}
        for name, q in questions.items():
            if q.get("type") == "noul":
                q_spec[name] = {
                    "type": "score_0_to_1",
                    "instructions": q.get("instructions", ""),
                }
            else:
                q_spec[name] = {
                    "instructions": q.get("instructions", ""),
                    "choices": [
                        {"key": c["key"], "description": c.get("description", "")}
                        for c in (q.get("choices") or [])
                    ],
                }
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a configuration decision model. Answer every question "
                    "using ONLY valid choice keys from the provided schema. Reply with "
                    'a single JSON object mapping each question name to {"choice": "<key>", '
                    '"confidence": <0.0-1.0>} (or {"noul": <0.0-1.0>} for score_0_to_1). '
                    "No prose outside JSON."
                ),
            },
            {
                "role": "user",
                "content": f"{state}\n\nQuestions (JSON):\n{json.dumps(q_spec, ensure_ascii=False)}",
            },
        ]
        try:
            text = self.llm.chat(messages, max_tokens=self.max_tokens, temperature=0.0)
        except Exception as e:
            raise D3Error(f"decision LLM call failed: {e}") from e
        answers = _normalize_llm_answers(_extract_json_object(text), questions)
        self.calls += 1
        if cp is not None:
            fd, tmp = tempfile.mkstemp(dir=self.cache_dir)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(answers, f)
            os.replace(tmp, cp)
        return answers


def build_decision_client(
    backend: str = "auto",
    *,
    model: str | None = None,
    url: str | None = None,
    local_url: str | None = None,
    router_url: str | None = None,
    api_key: str | None = None,
    cache_dir: str | Path | None = None,
    timeout: float = 25.0,
    retries: int = 3,
    llm: Any | None = None,
) -> DecisionClient:
    """Construct a DecisionClient for a System One model or any chat LLM."""
    kind = str(backend or "auto").strip().lower()
    if kind in {"none", "null", "off"}:
        return NullClient()
    legacy_local_d3 = kind == "auto" and local_url and not url and not router_url
    if kind == "local_d3" or legacy_local_d3:
        from recipe_lab.rsi.d3.local import LOCAL_URL, LocalD3Client

        return LocalD3Client(
            version=model or "base",
            url=local_url or url or LOCAL_URL,
            cache_dir=cache_dir,
            timeout=max(timeout, 60.0),
        )
    local_systemone = kind in {
        "local_systemone",
        "systemone",
        "local_decision",
        "router_systemone",
    }
    auto_local = kind == "auto" and (
        router_url or local_url or (url and "systemone" in url)
    )
    if local_systemone or auto_local:
        return LocalSystemOneClient(
            model=model,
            url=url or local_url,
            router_url=router_url,
            cache_dir=cache_dir,
            timeout=max(timeout, 60.0),
            retries=retries,
        )
    if kind in {"router_llm", "openai_chat", "chat_llm", "llm"}:
        from recipe_lab.rsi.feedback.llm import ALIAS

        base = (
            (router_url or url or "http://127.0.0.1:8899")
            if kind == "router_llm"
            else (url or router_url or "http://127.0.0.1:8000/v1")
        )
        base = base.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        return LLMDecisionClient(
            llm=llm,
            base_url=base,
            model=model or (ALIAS if kind == "router_llm" else "gpt-4o-mini"),
            api_key=api_key,
            cache_dir=cache_dir,
            timeout=max(timeout, 30.0),
        )
    # hosted_d3 / d3, or auto with no local router: hosted System One.
    return D3Client(
        model=model or DEFAULT_MODEL,
        url=url,
        api_key=api_key,
        cache_dir=cache_dir,
        timeout=timeout,
        retries=retries,
    )

"""Point DeepSeek Harness at a Router gateway, as `vllm-sr connect deepseek-harness`
does.

DeepSeek Harness (dsh) builds each profile from its bundles, then the profile's
own patch, $DSH_HOME/profiles/<profile>/cordis.patch.yml (DSH_HOME is ~/.dsh by
default): a YAML list of entries named by id. The command owns one provider in
the llm-pi-ai entry, and the agent-default-model entry's config, which new
sessions start on. A patch replaces an entry's config whole, so the providers
the llm-pi-ai entry holds already stay beside connect's. The provider names the
variable that holds the key (apiKeyEnv), never the key. dsh writes the patch
with comments at its top, which are kept; a comment below them, or a !!js
expression, is refused rather than lost.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from cli import harness_connect as hc

PROVIDER = hc.PROVIDER
HOME_VARIABLE = "DSH_HOME"
FILE = "cordis.patch.yml"
# The profile `dsh web` boots, its main app; `headless` answers one task.
DEFAULT_PROFILE = "web"
PROVIDER_KEY = f"llm-pi-ai/config/providers/{PROVIDER}"
DEFAULT_MODEL_KEY = "agent-default-model/config"


def home(env: dict[str, str]) -> Path:
    return Path(env.get(HOME_VARIABLE) or str(Path.home() / ".dsh"))


def profile_dir(env: dict[str, str], profile: str) -> Path:
    return home(env) / "profiles" / profile


def provider(
    gateway: str,
    model: str,
    key_env: str,
    context_window: int | None,
    max_tokens: int,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The provider on the gateway's Chat Completions API (openai-completions),
    with one model, the entrypoint, and its output limit: dsh asks for 128,000
    tokens for a model it does not know. dsh refuses a provider without a key
    (0.3.0-rc.4), so key_env is named for a listener without keys too. dsh sends
    no session header on this API; promptCacheKeyMode has it send its session as
    prompt_cache_key, which the Router's session protection keys on."""
    entry: dict[str, Any] = {"id": model, "name": model, "maxTokens": max_tokens}
    if context_window:
        entry["contextWindow"] = context_window
    found: dict[str, Any] = {
        "displayName": "vLLM Semantic Router",
        "api": "openai-completions",
        "baseURL": gateway.rstrip("/") + "/v1",
        "apiKeyEnv": key_env,
        "compat": {"promptCacheKeyMode": "enabled"},
        "models": [entry],
    }
    if headers:
        found["headers"] = headers
    return found


def owned(model: str, entry: dict[str, Any]) -> dict[str, Any]:
    return {
        PROVIDER_KEY: entry,
        DEFAULT_MODEL_KEY: {"provider": PROVIDER, "model": model},
    }


def change(directory: Path, model: str, entry: dict[str, Any]) -> hc.Change:
    return hc.Change(directory / FILE, "yaml-entries", owned(model, entry))


def overlay(model: str, entry: dict[str, Any]) -> str:
    """A patch that lays the provider and the default model over a profile for one
    run, as dsh --patch takes it."""
    return yaml.safe_dump(
        [
            {"id": "llm-pi-ai", "config": {"providers": {PROVIDER: entry}}},
            {
                "id": "agent-default-model",
                "config": owned(model, entry)[DEFAULT_MODEL_KEY],
            },
        ],
        sort_keys=False,
    )


def connections(manifest_dir: Path) -> list[dict[str, Any]]:
    """What the undo record in a profile's directory says connect set up: the
    provider in its patch, and whether the patch still holds it."""
    record = json.loads(hc.read(manifest_dir / hc.MANIFEST) or "{}")
    found = []
    for item in record.get("files") or []:
        if item["kind"] != "yaml-entries":
            continue
        written = (item["keys"].get(PROVIDER_KEY) or {}).get("written")
        if not isinstance(written, dict):
            continue
        model = (written.get("models") or [{}])[0]
        key_env = written.get("apiKeyEnv")
        found.append(
            {
                "harness": "deepseek-harness",
                "profile": Path(item["path"]).parent.name,
                "gateway": str(written.get("baseURL") or "").removesuffix("/v1")
                or None,
                "model": model.get("id"),
                "context_window": model.get("contextWindow"),
                "login": "gateway key" if key_env else "no key",
                "key_env": key_env,
                "files": [hc.file_state(item)],
            }
        )
    return found

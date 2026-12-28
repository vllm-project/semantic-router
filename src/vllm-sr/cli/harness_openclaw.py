"""Point OpenClaw at a Router gateway, as `vllm-sr connect openclaw` does.

OpenClaw reads its configuration from openclaw.json in its state directory
($OPENCLAW_STATE_DIR, by default ~/.openclaw), or from the file
$OPENCLAW_CONFIG_PATH names. The command owns one provider there,
models.providers.vllm-sr, and the default model, agents.defaults.model.primary,
and leaves every other setting as it was. The provider names the variable that
holds the key, as "${VLLM_SR_API_KEY}", which OpenClaw substitutes when it loads
the file; the key itself is never written. OpenClaw reads the file as JSON5, so
a file with comments or trailing commas is refused rather than rewritten
without them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cli import harness_connect as hc

PROVIDER = hc.PROVIDER
FILE = "openclaw.json"
STATE_VARIABLE = "OPENCLAW_STATE_DIR"
CONFIG_VARIABLE = "OPENCLAW_CONFIG_PATH"


def config_path(env: dict[str, str]) -> Path:
    if env.get(CONFIG_VARIABLE):
        return Path(env[CONFIG_VARIABLE])
    state = env.get(STATE_VARIABLE) or str(Path.home() / ".openclaw")
    return Path(state) / FILE


def provider(
    gateway: str,
    model: str,
    key_env: str | None,
    context_window: int | None,
    max_tokens: int,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The provider entry: the gateway's Chat Completions API and one model, the
    entrypoint, with the window OpenClaw compacts against and the output limit
    it asks for. supportsPromptCacheKey has OpenClaw send its session as
    prompt_cache_key, which Router Replay groups a run by. A listener without
    keys gets a placeholder, which OpenClaw accepts as a local marker."""
    entry: dict[str, Any] = {"id": model, "name": model, "maxTokens": max_tokens}
    if context_window:
        entry["contextWindow"] = context_window
    entry["compat"] = {"supportsPromptCacheKey": True, "supportsUsageInStreaming": True}
    found: dict[str, Any] = {
        "name": "vLLM Semantic Router",
        "baseUrl": gateway.rstrip("/") + "/v1",
        "apiKey": f"${{{key_env}}}" if key_env else hc.NO_KEY,
        "api": "openai-completions",
        "models": [entry],
    }
    if headers:
        found["headers"] = headers
    return found


def owned(model: str, entry: dict[str, Any]) -> dict[str, Any]:
    """The keys connect owns in openclaw.json: its provider, and the default model,
    named as OpenClaw names a model: its provider, then its id."""
    return {
        f"models/providers/{PROVIDER}": entry,
        "agents/defaults/model/primary": f"{PROVIDER}/{model}",
    }


def change(path: Path, model: str, entry: dict[str, Any]) -> hc.Change:
    return hc.Change(path, "json", owned(model, entry))


def check_config(model: str, entry: dict[str, Any], workspace: Path) -> str:
    """The configuration the check runs OpenClaw on, in a state directory of its
    own: the provider and the default model alone, and the check's workspace."""
    held: dict[str, Any] = {}
    for key, value in owned(model, entry).items():
        hc._put(held, key.split("/"), value)
    held["agents"]["defaults"]["workspace"] = str(workspace)
    return json.dumps(held, indent=2)


def connections(manifest_dir: Path) -> list[dict[str, Any]]:
    """What the undo record beside openclaw.json says connect set up: the provider,
    and whether the file still holds it."""
    record = json.loads(hc.read(manifest_dir / hc.MANIFEST) or "{}")
    found = []
    for item in record.get("files") or []:
        if item["kind"] != "json" or not item["path"].endswith(FILE):
            continue
        written = (item["keys"].get(f"models/providers/{PROVIDER}") or {}).get(
            "written"
        )
        if not isinstance(written, dict):
            continue
        model = (written.get("models") or [{}])[0]
        api_key = str(written.get("apiKey") or "")
        key_env = api_key[2:-1] if api_key.startswith("${") else None
        found.append(
            {
                "harness": "openclaw",
                "gateway": str(written.get("baseUrl") or "").removesuffix("/v1")
                or None,
                "model": model.get("id"),
                "context_window": model.get("contextWindow"),
                "login": "gateway key" if key_env else "no key",
                "key_env": key_env,
                "files": [hc.file_state(item)],
            }
        )
    return found

"""Point Copilot CLI and Cursor CLI at a Router gateway, as `vllm-sr connect
copilot-cli` and `vllm-sr connect cursor` do.

Both read their gateway only from the environment they start in: Copilot CLI's
bring-your-own-key provider from COPILOT_PROVIDER_* (with it set, Copilot CLI
needs no GitHub sign-in), and Cursor's local CLI, cursor-agent-local, in its
authless mode from CURSOR_LOCAL_AGENT_* (no Cursor sign-in or Cursor service).
The command owns one shell file in the harness's home, vllm-sr.env, which sets
them when it is loaded. The file holds no key: its key line reads
$VLLM_SR_API_KEY when it is loaded. It first unsets the key variable, so a key an
earlier file left in the shell never reaches this gateway.
"""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cli import harness_connect as hc

FILE = "vllm-sr.env"


@dataclass(frozen=True)
class Spec:
    """A harness that reads its gateway from its environment."""

    harness: str
    binary: str
    url: str  # the variable that names the gateway
    model: str  # the variable that names the entrypoint
    key: str  # the variable the key goes in
    headers: str  # the variable of extra request headers, `Name: Value` lines
    # what a shell may still hold for another provider: a credential that wins
    # over the key, or a setting that sends the calls elsewhere
    clears: tuple[str, ...] = ()

    def header_value(self, headers: dict[str, str]) -> str:
        return "\n".join(f"{name}: {value}" for name, value in headers.items())


COPILOT = Spec(
    harness="copilot-cli",
    binary="copilot",
    url="COPILOT_PROVIDER_BASE_URL",
    model="COPILOT_MODEL",
    key="COPILOT_PROVIDER_API_KEY",
    headers="COPILOT_PROVIDER_HEADERS",
    # copilot help environment (1.0.129): the key command and bearer token win
    # over the key, and a providers file named here wins over the base URL
    clears=(
        "COPILOT_PROVIDERS_CONFIG",
        "COPILOT_PROVIDER_API_KEY_COMMAND",
        "COPILOT_PROVIDER_BEARER_TOKEN",
        "COPILOT_PROVIDER_HEADERS",
        "COPILOT_PROVIDER_WIRE_MODEL",
        "COPILOT_PROVIDER_MODEL_ID",
        "COPILOT_PROVIDER_TRANSPORT",
        "COPILOT_PROVIDER_AZURE_API_VERSION",
        "COPILOT_PROVIDER_MAX_PROMPT_TOKENS",
    ),
)
CURSOR = Spec(
    harness="cursor",
    binary="cursor-agent-local",
    url="CURSOR_LOCAL_AGENT_BASE_URL",
    model="CURSOR_MODEL",
    key="CURSOR_LOCAL_AGENT_API_KEY",
    headers="CURSOR_LOCAL_AGENT_HEADERS",
    clears=(
        "CURSOR_LOCAL_AGENT_API_KEY_HELPER",
        "CURSOR_LOCAL_AGENT_API_KEY_HELPER_TTL_MS",
        "CURSOR_LOCAL_AGENT_HEADERS",
    ),
)
SPECS = {spec.harness: spec for spec in (COPILOT, CURSOR)}


def home(spec: Spec, env: dict[str, str]) -> Path:
    """Copilot CLI's home, $COPILOT_HOME or ~/.copilot, or Cursor CLI's, ~/.cursor."""
    user = Path(env.get("HOME") or Path.home())
    if spec is COPILOT:
        return Path(env.get("COPILOT_HOME") or user / ".copilot")
    return user / ".cursor"


def settings(
    spec: Spec, gateway: str, model: str, context_window: int | None, max_output: int
) -> dict[str, str]:
    """The harness's variables other than the key. Both take the gateway's /v1.
    Copilot CLI speaks Chat Completions to an OpenAI-compatible provider and
    assumes 128,000 prompt tokens for a model it does not know, so it gets the
    model's limits: output at most a quarter of the window and the prompt the
    rest, since its opening request alone took 14,266 tokens (1.0.129,
    Qwen3-32B) and it sends nothing when its system prompt and tools do not fit.
    Cursor CLI has no setting for a model's window; the authless mode has it
    sign in to no Cursor account and call no Cursor service."""
    found = {spec.url: gateway.rstrip("/") + "/v1", spec.model: model}
    if spec is CURSOR:
        return {**found, "CURSOR_ENABLE_AUTHLESS": "1"}
    if context_window:
        max_output = min(max_output, context_window // 4)
    found = {
        **found,
        "COPILOT_PROVIDER_TYPE": "openai",
        "COPILOT_PROVIDER_WIRE_API": "completions",
        "COPILOT_PROVIDER_MAX_OUTPUT_TOKENS": str(max_output),
    }
    if context_window:
        found["COPILOT_PROVIDER_MAX_PROMPT_TOKENS"] = str(context_window - max_output)
    return found


def unset(spec: Spec, values: dict[str, str], key_env: str | None) -> list[str]:
    """What the file unsets before it sets its own: the key, unless the key is
    read from that same variable, and what spec.clears names."""
    dropped = [] if key_env == spec.key else [spec.key]
    return [*dropped, *(name for name in spec.clears if name not in values)]


def text(spec: Spec, values: dict[str, str], key_env: str | None) -> str:
    """The shell file that sets the harness's variables when it is loaded, with
    the key read from key_env, never written."""
    command = f"vllm-sr connect {spec.harness}"
    lines = [
        f"# {command}: {spec.binary}'s gateway settings. Load them in the shell",
        f"# that starts {spec.binary}; {command} --undo removes them.",
        f"unset {' '.join(unset(spec, values, key_env))}",
        *(f"export {name}={shlex.quote(value)}" for name, value in values.items()),
    ]
    if key_env:
        lines += [f'{spec.key}="${{{key_env}}}"', f"export {spec.key}"]
    return "\n".join(lines) + "\n"


def change(spec: Spec, env: dict[str, str], body: str) -> hc.Change:
    return hc.Change(home(spec, env) / FILE, "file", {"file": body}, private=True)


def written(body: str) -> dict[str, str]:
    """What a file connect wrote sets: each exported variable, and the variable
    its key line reads as key_env."""
    found = {}
    for match in re.finditer(r"^export (\w+)=(.*)$", body, re.M):
        try:
            found[match.group(1)] = " ".join(shlex.split(match.group(2)))
        except ValueError:
            continue
    if read := re.search(r'^\w+="\$\{(\w+)\}"$', body, re.M):
        found["key_env"] = read.group(1)
    return found


def connections(manifest_dir: Path) -> list[dict[str, Any]]:
    """What the undo record beside the file says connect set up, and whether the
    file still holds exactly that: a line added to it can point the harness at
    another gateway."""
    record = hc.read(manifest_dir / hc.MANIFEST)
    found = []
    for item in json.loads(record or "{}").get("files") or []:
        body = ((item.get("keys") or {}).get("file") or {}).get("written")
        if item["kind"] != "file" or not item["path"].endswith(FILE):
            continue
        spec = next(
            (s for s in SPECS.values() if f"export {s.url}=" in str(body)), None
        )
        if spec is None:
            continue
        values = written(body)
        state = hc.file_state(item)
        if state["state"] == "as written" and hc.read(Path(item["path"])) != body:
            state["state"] = "changed"
        window = None
        if "COPILOT_PROVIDER_MAX_PROMPT_TOKENS" in values:
            window = int(values["COPILOT_PROVIDER_MAX_PROMPT_TOKENS"]) + int(
                values["COPILOT_PROVIDER_MAX_OUTPUT_TOKENS"]
            )
        found.append(
            {
                "harness": spec.harness,
                "gateway": values.get(spec.url, "").removesuffix("/v1") or None,
                "model": values.get(spec.model),
                "context_window": window,
                "login": "gateway key" if values.get("key_env") else "no key",
                "key_env": values.get("key_env"),
                "files": [state],
            }
        )
    return found

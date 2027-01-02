"""`vllm-sr connect antigravity`: route Antigravity's CLI (agy) through a Router gateway."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import click

from cli import harness_agy as ha
from cli import harness_check as hk
from cli import harness_connect as hc
from cli import harness_router_check as rc
from cli import harness_session as hs
from cli.commands import connect as base
from cli.terminal import echo, warning


def _agy_options(command):
    return base._options(command, launch_and_vsr=False, launch=True, key_command=False)


@click.command("antigravity")
@_agy_options
def antigravity(
    router_config,
    base_url,
    serve,
    model,
    api_key_env,
    dry_run,
    undo,
    context_window,
    yes,
    check,
    launch,
    harness_args,
):
    """Route Antigravity's model calls through the gateway, in the gateway mode of
    its user configuration, ~/.gemini/config/config.json."""
    env = dict(os.environ)
    path = ha.config_path(env)
    base._check_launch(launch, harness_args, undo, check=check)
    if undo:
        base._undo(path.parent, dry_run)
        return
    gateway, doc = base._gateway(router_config, base_url)
    base._caller_login("antigravity", doc, model)
    base._start_router(gateway, router_config, base_url, serve, dry_run)
    token, from_env = hc.token_from(env, api_key_env)
    base._require_key(doc, base_url, from_env, api_key_env, False, model)
    live = base._from_running_router(router_config, base_url)
    base._require_ready(gateway, doc, model, token, live)
    key = token if from_env else None
    context_window, notes = base._context_window(doc, model, context_window)
    limit = rc.output_limit(doc, model)
    models = ha.model_settings(model, context_window, limit)
    if launch:
        session_id = hs.session_id()
        overlay = {**ha.launch_env(gateway, model, key), hs.SESSION_ENV: session_id}
        notes.append(
            "--launch sets the gateway for this session through agy's"
            " AGY_LLM_GATEWAY_* variables; agy then lists the gateway's models and"
            " asks each for up to 65,535 output tokens."
        )
        base._launch_with(
            "antigravity",
            lambda _: ["agy", *harness_args],
            doc,
            gateway,
            model,
            token,
            notes,
            dry_run,
            overlay,
            path.parent,
        )
    changes = [
        ha.change(path, ha.gateway_settings(gateway, key), models, key),
        ha.hooks_change(ha.hooks_path(env)),
    ]
    notes.append(
        f"agy's {', '.join(ha.GOOGLE_ONLY_TOOLS)} asks Google Search, which the"
        " gateway does not serve, and no agy setting removes it, so a hook in"
        f" {ha.HOOKS} denies it with that reason."
    )
    label = f"<${api_key_env}>" if from_env else ""
    secrets = [token] if from_env else []
    if not base._run(
        "antigravity",
        changes,
        path.parent,
        label,
        doc,
        dry_run,
        yes,
        notes,
        (),
        model,
        gateway=gateway,
        token=token,
    ):
        if check:
            _check(gateway, key, models, env, secrets, written=False)
        return
    if from_env:
        warning(
            f"{path} now holds the API key from ${api_key_env}: agy reads it as"
            " text and runs no command for it."
        )
    if overriding := sorted(k for k in env if k.startswith(ha.VARIABLES)):
        warning(
            f"Your shell exports {', '.join(overriding)}, which agy takes over"
            f" {path}. Unset them to use what connect wrote."
        )
    if check:
        _check(gateway, key, models, env, secrets)
    echo(f"Start Antigravity with: agy (or agy --model {model})")


def _check(gateway, key, models, env, secrets, written=True) -> None:
    """Run agy once in print mode through the gateway, with a home of its own that
    holds only the configuration connect wrote, or would write, with the check's
    own mark on its requests; the AGY_LLM_GATEWAY_* variables of your shell,
    which would win over it, are left out of that run."""
    headers = {rc.PROBE_HEADER: rc.PROBE_VALUE}
    with tempfile.TemporaryDirectory(prefix="vllm-sr-check-") as home:

        def argv(_private: Path, _work: Path) -> list[str]:
            settings = ha.owned(ha.gateway_settings(gateway, key, headers), models)
            hc.write_private(
                ha.config_path({"HOME": home}), json.dumps(settings, indent=2)
            )
            return hk.agy_argv(models["defaultModelId"])

        isolated = {k: v for k, v in env.items() if not k.startswith(ha.VARIABLES)}
        base._check("antigravity", argv, {**isolated, "HOME": home}, secrets, written)

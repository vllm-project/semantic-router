"""`vllm-sr connect opencode`: route OpenCode through a Router gateway."""

from __future__ import annotations

import json
import os
from pathlib import Path

import click

from cli import harness_check as hk
from cli import harness_connect as hc
from cli import harness_opencode as ho
from cli import harness_router_check as rc
from cli import harness_session as hs
from cli.commands import connect as base
from cli.terminal import echo, warning


def _opencode_options(command):
    return base._options(command, launch_and_vsr=False, launch=True, key_command=False)


@click.command("opencode")
@_opencode_options
def opencode(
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
    """Route OpenCode's model calls through the gateway, as a provider in its
    opencode.json that new sessions start on."""
    env = dict(os.environ)
    directory = ho.config_dir(env)
    base._check_launch(launch, harness_args, undo, check=check)
    if undo:
        base._undo(directory, dry_run)
        return
    if (directory / "opencode.jsonc").exists() and not (directory / ho.FILE).exists():
        raise click.ClickException(
            f"{directory / 'opencode.jsonc'} may hold comments, which connect would"
            f" lose. Move its settings to {directory / ho.FILE}, or add the provider"
            " by hand as the docs show."
        )
    gateway, doc = base._gateway(router_config, base_url)
    base._caller_login("opencode", doc, model)
    if ho.stored_key(env):
        raise click.ClickException(
            f"{ho.STORED_KEY}. Remove it with opencode auth logout and run"
            " this again. Nothing was written."
        )
    base._start_router(gateway, router_config, base_url, serve, dry_run)
    token, from_env = hc.token_from(env, api_key_env)
    base._require_key(doc, base_url, from_env, api_key_env, False, model)
    live = base._from_running_router(router_config, base_url)
    base._require_ready(gateway, doc, model, token, live)
    key_env = api_key_env if from_env else None
    context_window, notes = base._context_window(doc, model, context_window)
    version = ho.major(env)
    limit = rc.output_limit(doc, model)
    entry = ho.provider(gateway, model, key_env, context_window, limit, version)
    if launch:
        session_id = hs.session_id()
        launched = ho.provider(
            gateway,
            model,
            key_env,
            context_window,
            limit,
            version,
            {hs.SESSION_HEADER: session_id},
        )
        overlay = {
            ho.CONTENT_VARIABLE: ho.content(model, launched),
            hs.SESSION_ENV: session_id,
        }
        base._launch_with(
            "opencode",
            lambda _: ["opencode", *harness_args],
            doc,
            gateway,
            model,
            token,
            notes,
            dry_run,
            overlay,
            directory,
        )
    secrets = [token] if from_env else []
    change = ho.change(directory, model, entry)
    if not base._run(
        "opencode",
        [change],
        directory,
        "",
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
            _check(model, entry, env, secrets, version, written=False)
        return
    if from_env:
        echo(
            f"OpenCode reads the key from ${api_key_env}; keep it set when you start it."
        )
    if not context_window:
        echo(
            f"OpenCode does not know {model}, so it compacts on a window of its own;"
            " --context-window gives it the gateway's."
        )
    if check:
        _check(model, entry, env, secrets, version)
    for project in (Path.cwd() / ho.FILE, Path.cwd() / ".opencode" / ho.FILE):
        if _sets_model(project):
            warning(
                f"{project} sets model, which OpenCode started in this directory takes"
                " over the one connect wrote. Remove it there to use the gateway here."
            )
    echo(
        f"Start OpenCode with: opencode (or opencode --model {ho.owned(model, entry)['model']})"
    )


def _sets_model(path: Path) -> bool:
    try:
        return "model" in json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False


def _with_probe(entry: dict) -> dict:
    """The provider with the check's own mark on its requests, so Router Replay
    records the run as a check."""
    mark = {rc.PROBE_HEADER: rc.PROBE_VALUE}
    if "npm" in entry:
        options = entry["options"]
        headers = {**options.get("headers", {}), **mark}
        return {**entry, "options": {**options, "headers": headers}}
    return {**entry, "headers": {**entry.get("headers", {}), **mark}}


def _check(model, entry, env, secrets, version, written=True) -> None:
    """Run OpenCode once through the gateway with the provider connect wrote, or
    would write, laid over its configuration for that run only."""
    overlay = {ho.CONTENT_VARIABLE: ho.content(model, _with_probe(entry)), **ho.QUIET}
    base._check(
        "opencode",
        lambda *_: hk.opencode_argv(
            ho.owned(model, entry)["model"],
            "shell" if version >= ho.PROVIDERS_SINCE else "bash",
        ),
        {**env, **overlay},
        secrets,
        written=written,
    )

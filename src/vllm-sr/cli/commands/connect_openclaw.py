"""`vllm-sr connect openclaw`: route OpenClaw through a Router gateway."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from secrets import token_hex

import click

from cli import harness_check as hk
from cli import harness_connect as hc
from cli import harness_openclaw as hw
from cli import harness_router_check as rc
from cli.commands import connect as base
from cli.terminal import echo


def _openclaw_options(command):
    return base._options(command, launch_and_vsr=False, key_command=False)


@click.command("openclaw")
@_openclaw_options
def openclaw(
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
):
    """Route OpenClaw's model calls through the gateway, as a provider in its
    openclaw.json that becomes its default model."""
    env = dict(os.environ)
    path = hw.config_path(env)
    base._check_launch(False, (), undo, check=check)
    if undo:
        base._undo(path.parent, dry_run)
        return
    gateway, doc = base._gateway(router_config, base_url)
    base._caller_login("openclaw", doc, model)
    base._start_router(gateway, router_config, base_url, serve, dry_run)
    token, from_env = hc.token_from(env, api_key_env)
    base._require_key(doc, base_url, from_env, api_key_env, False, model)
    live = base._from_running_router(router_config, base_url)
    base._require_ready(gateway, doc, model, token, live)
    key_env = api_key_env if from_env else None
    context_window, notes = base._context_window(doc, model, context_window)
    entry = hw.provider(
        gateway, model, key_env, context_window, rc.output_limit(doc, model)
    )
    notes.append(
        "OpenClaw sends no session header; the provider has it send its session as"
        " prompt_cache_key, which session protection holds it by and Router"
        " Replay groups a run by."
    )
    secrets = [token] if from_env else []
    change = hw.change(path, model, entry)
    if not base._run(
        "openclaw",
        [change],
        path.parent,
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
            _check(model, entry, env, secrets, written=False)
        return
    if from_env:
        echo(
            f"OpenClaw reads the key from ${api_key_env} when it loads its"
            " configuration; keep it set where its gateway runs."
        )
    if check:
        _check(model, entry, env, secrets)
    echo(
        "Restart OpenClaw's gateway (openclaw gateway restart) so it loads the"
        " provider, or start a turn with: openclaw agent --local --message <task>"
    )


def _check(model, entry, env, secrets, written=True) -> None:
    """Run OpenClaw's embedded agent once through the gateway, in a state directory
    of its own that holds only the provider connect wrote, or would write, with
    the check's own mark on its requests; none of your OpenClaw state is read or
    changed."""
    probe = {**entry, "headers": {rc.PROBE_HEADER: rc.PROBE_VALUE}}
    session = f"vllm-sr-check-{token_hex(4)}"
    with tempfile.TemporaryDirectory(prefix="vllm-sr-check-") as state:

        def argv(_private: Path, work: Path) -> list[str]:
            config = Path(state) / hw.FILE
            hc.write_private(config, hw.check_config(model, probe, work))
            return hk.openclaw_argv(session)

        isolated = {**env, hw.STATE_VARIABLE: state}
        isolated.pop(hw.CONFIG_VARIABLE, None)
        base._check("openclaw", argv, isolated, secrets, written=written)

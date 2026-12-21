"""`vllm-sr connect copilot-cli` and `vllm-sr connect cursor`: route Copilot CLI
and Cursor's local CLI through a Router gateway, from a shell file each loads."""

from __future__ import annotations

import functools
import os
import re
import shlex
import tempfile

import click

from cli import harness_check as hk
from cli import harness_connect as hc
from cli import harness_envfile as he
from cli import harness_router_check as rc
from cli import harness_session as hs
from cli.commands import connect as base
from cli.terminal import echo


@click.command("copilot-cli")
@functools.partial(base._options, launch_and_vsr=False, launch=True, key_command=False)
def copilot_cli(**options):
    """Route Copilot CLI's model calls through the gateway, as its
    bring-your-own-key provider, from a shell file in its home."""
    _connect(he.COPILOT, **options)


# Cursor CLI has no setting for a model's context window, so it takes none
@click.command("cursor")
@functools.partial(
    base._options,
    launch_and_vsr=False,
    launch=True,
    key_command=False,
    context_window=False,
)
def cursor(**options):
    """Route Cursor CLI's local agent (cursor-agent-local) through the gateway,
    in its authless mode, from a shell file in ~/.cursor."""
    _connect(he.CURSOR, context_window=None, **options)


def _connect(
    spec: he.Spec,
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
    env = dict(os.environ)
    harness = spec.harness
    home = he.home(spec, env)
    base._check_launch(launch, harness_args, undo, check=check)
    if not re.fullmatch(r"[A-Za-z_]\w*", api_key_env):
        raise click.BadParameter(
            "the file reads the key from it, so it is a shell variable's name",
            param_hint="--api-key-env",
        )
    if undo:
        base._undo(home, dry_run)
        return
    gateway, doc = base._gateway(router_config, base_url)
    base._start_router(gateway, router_config, base_url, serve, dry_run)
    token, from_env = hc.token_from(env, api_key_env)
    base._require_key(doc, base_url, from_env, api_key_env, False)
    live = base._from_running_router(router_config, base_url)
    base._require_ready(gateway, doc, model, token, live)
    window, notes = (
        (None, [])
        if spec is he.CURSOR
        else base._context_window(doc, model, context_window)
    )
    values = he.settings(spec, gateway, model, window, rc.output_limit(doc, model))
    # what the harness holds once the file is loaded; only that key reaches it
    loaded = {**values, **({spec.key: token} if from_env else {})}
    dropped = {spec.key, *he.unset(spec, values, None)}
    env = {k: v for k, v in env.items() if k not in dropped}
    secrets = [token] if from_env else []
    if launch:
        session_id = hs.session_id()
        overlay = {
            **loaded,
            spec.headers: spec.header_value({hs.SESSION_HEADER: session_id}),
            hs.SESSION_ENV: session_id,
        }
        # the harness starts from this process's environment, where a key or a
        # provider setting for another gateway would otherwise reach this one
        for name in dropped:
            os.environ.pop(name, None)
        base._launch_with(
            harness,
            lambda _: [spec.binary, "--model", model, *harness_args],
            doc,
            gateway,
            model,
            token,
            notes,
            dry_run,
            overlay,
            home,
        )
    change = he.change(
        spec, env, he.text(spec, values, api_key_env if from_env else None)
    )
    if not base._run(harness, [change], home, "", doc, dry_run, yes, notes, (), model):
        if check:
            _check(spec, model, env, loaded, secrets, written=False)
        return
    if from_env:
        echo(
            f"The file reads the key from ${api_key_env} when it is loaded, so set"
            " it first."
        )
    base._probe_or_say_why(gateway, harness, model, token, doc)
    if check:
        _check(spec, model, env, loaded, secrets)
    path = shlex.quote(str(change.path))
    echo(
        f"{spec.binary} reads these only from the shell it starts in: run . {path}"
        " there, or add that line to your shell's startup file. Then start it with:"
        f" {spec.binary} --model {model}. Or start it once with them: vllm-sr"
        f" connect {harness} --launch."
    )


def _check(spec, model, env, loaded, secrets, written=True) -> None:
    """Run the harness once with the variables the file sets, and the check's
    own mark on its requests, in a home of the check's own, so the session
    joins none of yours: Copilot CLI's $COPILOT_HOME, Cursor CLI's $HOME."""
    argv = hk.copilot_argv if spec is he.COPILOT else hk.cursor_argv
    place = "COPILOT_HOME" if spec is he.COPILOT else "HOME"
    mark = spec.header_value({rc.PROBE_HEADER: rc.PROBE_VALUE})
    with tempfile.TemporaryDirectory(prefix="vllm-sr-check-") as private_home:
        child = {**env, **loaded, spec.headers: mark, place: private_home}
        base._check(spec.harness, lambda _p, _w: argv(model), child, secrets, written)

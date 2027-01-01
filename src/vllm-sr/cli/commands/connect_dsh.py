"""`vllm-sr connect deepseek-harness`: route DeepSeek Harness through a Router gateway."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import click

from cli import harness_check as hk
from cli import harness_connect as hc
from cli import harness_dsh as hd
from cli import harness_router_check as rc
from cli import harness_session as hs
from cli.commands import connect as base
from cli.terminal import echo


def _dsh_options(command):
    command = click.option(
        "--profile",
        default=hd.DEFAULT_PROFILE,
        show_default=True,
        help="The dsh profile whose patch to write: web for dsh web, headless for"
        " one-shot tasks, or one of your own.",
    )(command)
    return base._options(command, launch_and_vsr=False, launch=True, key_command=False)


@click.command("deepseek-harness")
@_dsh_options
def deepseek_harness(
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
    profile,
):
    """Route DeepSeek Harness's model calls through the gateway, as a provider in
    a dsh profile's patch that new sessions start on."""
    env = dict(os.environ)
    directory = hd.profile_dir(env, profile)
    base._check_launch(launch, harness_args, undo, check=check)
    if undo:
        base._undo(directory, dry_run)
        return
    if not launch and not (directory / "cordis.yml").is_file():
        raise click.ClickException(
            f"dsh has not set up its {profile} profile yet ({directory}). Start it"
            f" once (dsh {profile}), which makes the profile, then run this again."
        )
    gateway, doc = base._gateway(router_config, base_url)
    base._caller_login("deepseek-harness", doc, model)
    base._start_router(gateway, router_config, base_url, serve, dry_run)
    token, from_env = hc.token_from(env, api_key_env)
    base._require_key(doc, base_url, from_env, api_key_env, False, model)
    live = base._from_running_router(router_config, base_url)
    base._require_ready(gateway, doc, model, token, live)
    context_window, notes = base._context_window(doc, model, context_window)
    limit = rc.output_limit(doc, model)
    entry = hd.provider(gateway, model, api_key_env, context_window, limit)
    notes.append(
        "DeepSeek Harness sends no session header; the provider has it send its"
        " session as prompt_cache_key, which session protection holds it by."
    )
    # dsh refuses a provider without a key, so a listener without keys still
    # gets the variable's name, and the harness needs any value in it
    keyless = {} if from_env else {api_key_env: hc.NO_KEY}
    if launch:
        session_id = hs.session_id()
        launched = hd.provider(
            gateway,
            model,
            api_key_env,
            context_window,
            limit,
            {hs.SESSION_HEADER: session_id},
        )

        def argv(private: Path) -> list[str]:
            patch = private / "vllm-sr.patch.yml"
            hc.write_private(patch, hd.overlay(model, launched))
            return ["dsh", "--profile", profile, "--patch", str(patch), *harness_args]

        base._launch_with(
            "deepseek-harness",
            argv,
            doc,
            gateway,
            model,
            token,
            notes,
            dry_run,
            {**keyless, hs.SESSION_ENV: session_id},
            directory,
        )
    secrets = [token] if from_env else []
    change = hd.change(directory, model, entry)
    if not base._run(
        "deepseek-harness",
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
            _check(model, entry, {**env, **keyless}, secrets, written=False)
        return
    if from_env:
        echo(f"dsh reads the key from ${api_key_env}; keep it set when you start it.")
    else:
        echo(
            f"dsh sends a key either way, and refuses to start without one, so"
            f" ${api_key_env} needs any value, such as {hc.NO_KEY}, since this"
            " gateway checks none."
        )
    if check:
        _check(model, entry, {**env, **keyless}, secrets)
    start = "".join(f"{name}={value} " for name, value in keyless.items())
    echo(f"Start DeepSeek Harness with: {start}dsh {profile}")


def _check(model, entry, env, secrets, written=True) -> None:
    """Run dsh's headless profile once through the gateway, in a dsh home of its
    own (no profile, session or credential of yours is read or changed), with the
    provider connect wrote, or would write, laid over it, and the check's own
    mark on its requests."""
    headers = {**entry.get("headers", {}), rc.PROBE_HEADER: rc.PROBE_VALUE}
    probe = {**entry, "headers": headers}
    with tempfile.TemporaryDirectory(prefix="vllm-sr-check-") as dsh_home:

        def argv(private: Path, _work: Path) -> list[str]:
            patch = private / "vllm-sr.patch.yml"
            hc.write_private(patch, hd.overlay(model, probe))
            return hk.dsh_argv(patch)

        isolated = {**env, hd.HOME_VARIABLE: dsh_home}
        base._check("deepseek-harness", argv, isolated, secrets, written=written)

"""Connect Claude Code, Codex CLI or Pi to a Router gateway."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import tempfile
import textwrap
import urllib.parse
from pathlib import Path

import click
import yaml

from cli import harness_agy as ha
from cli import harness_check as hk
from cli import harness_connect as hc
from cli import harness_dsh as hd
from cli import harness_envfile as he
from cli import harness_openclaw as hw
from cli import harness_opencode as ho
from cli import harness_pi as hp
from cli import harness_requirements as hr
from cli import harness_router_check as rc
from cli import harness_session as hs
from cli.chat_client import _listener_host_port, resolve_chat_base_url
from cli.commands import runtime
from cli.consts import IMAGE_PULL_POLICY_IF_NOT_PRESENT
from cli.router_management_client import RouterManagementClient, RouterManagementError
from cli.runtime_env_names import (
    local_model_names,
    matches_entrypoint,
    reject_listener_keys,
    requires_client_key,
    with_local_entrypoints,
)
from cli.runtime_management_config import _configured_management_port
from cli.runtime_stack import resolve_runtime_stack
from cli.terminal import echo, fields, heading, output_width, success, warning

# The vSR plugin's marketplace: this repository on GitHub.
VSR_SOURCE = "vllm-project/semantic-router"


def _title(harness: str) -> str:
    """The harness's name in a sentence, as the harness layer gives it."""
    return hr.get(harness).name


def _own_login(harness: str) -> str | None:
    """The provider whose login the harness sends a gateway, when it sends one
    (Pi picks among its own logins, and otherwise sends only the key its
    models.json names)."""
    return hr.get(harness).login


def _options(
    command,
    launch_and_vsr: bool = True,
    launch: bool | None = None,
    key_command: bool = True,
):
    """The options every harness takes; without launch_and_vsr, those only Claude
    Code and Codex take are left out: Pi has no vSR plugin, and no command-line
    setting that adds a provider for one session. launch (by default
    launch_and_vsr) adds --launch and the harness's own arguments, without
    --worktree and --home for a harness that takes neither; without key_command,
    --key-command is left out for a harness with no key helper."""
    launch = launch_and_vsr if launch is None else launch

    def theirs(option):
        return option if launch_and_vsr else None

    def launched(option):
        return option if launch else None

    def keyed(option):
        return option if key_command else None

    for option in reversed(
        [
            click.option(
                "--config",
                "router_config",
                default="config.yaml",
                show_default=True,
                type=click.Path(dir_okay=False, path_type=Path),
                help="The Router configuration: its first listener is the gateway, and it"
                " is checked for what the harness needs. Never edited.",
            ),
            click.option(
                "--base-url",
                default=None,
                help="The gateway's origin; otherwise derived from --config.",
            ),
            click.option(
                "--serve/--no-serve",
                default=True,
                help="Start the Router with vllm-sr serve --config when nothing answers"
                " at the configuration's first listener. Never with --base-url.",
            ),
            click.option(
                "--model",
                default="vllm-sr/auto",
                show_default=True,
                help="The entrypoint the harness asks for.",
            ),
            click.option(
                "--api-key-env",
                default="VLLM_SR_API_KEY",
                show_default=True,
                help="The variable that holds the entrypoint's API key.",
            ),
            click.option(
                "--dry-run",
                is_flag=True,
                help="Print the plan and the changes without writing anything.",
            ),
            click.option(
                "--undo",
                is_flag=True,
                help="Take back what earlier runs set; keys changed since are left as they are.",
            ),
            click.option(
                "--context-window",
                type=click.IntRange(min=1),
                default=None,
                help="The smallest context window, in tokens, of the models the gateway"
                " can pick; by default read from the configuration's model cards. The"
                " harness then budgets with it instead of a window of its own.",
            ),
            theirs(
                click.option(
                    "--vsr/--no-vsr",
                    default=True,
                    help="Also set up vSR (System One) beside the agent when the"
                    " listener publishes a System One model: install its plugin and"
                    " point it there.",
                )
            ),
            theirs(
                click.option(
                    "--vsr-source",
                    default=VSR_SOURCE,
                    show_default=True,
                    help="Where the vSR plugin installs from: a marketplace's"
                    " owner/repo, Git URL, or a local checkout.",
                )
            ),
            click.option("--yes", is_flag=True, help="Write without asking."),
            click.option(
                "--check",
                is_flag=True,
                help="Then run the harness itself once on a tiny task through the"
                " gateway, with what was written (or, with --dry-run, would be), and"
                " report each step. Spends a few short model calls on your login or"
                " key.",
            ),
            launched(
                click.option(
                    "--launch",
                    is_flag=True,
                    help="Start the harness through the gateway for this session only,"
                    " writing none of its settings; arguments after -- go to the"
                    " harness.",
                )
            ),
            theirs(
                click.option(
                    "--worktree",
                    metavar="DIRECTORY|new[:NAME]",
                    default=None,
                    help="With --launch, start the harness in this existing git"
                    " worktree, or with new (new:NAME) in a new one: branch"
                    " vllm-sr/NAME and the worktree <checkout>-NAME beside this"
                    " checkout, from its HEAD. Nothing is switched or removed.",
                )
            ),
            theirs(
                click.option(
                    "--home",
                    "harness_home",
                    type=click.Path(
                        exists=True, file_okay=False, resolve_path=True, path_type=Path
                    ),
                    default=None,
                    help="With --launch, run the harness with this home"
                    " ($CLAUDE_CONFIG_DIR or $CODEX_HOME) in place of yours, for another"
                    " login. Nothing is copied into it.",
                )
            ),
            keyed(
                click.option(
                    "--key-command",
                    metavar="CMD",
                    default=None,
                    help="A shell command that prints the entrypoint's API key, in place of"
                    " --api-key-env: written as the harness's own key helper (Claude"
                    " Code's apiKeyHelper, the Codex provider's auth command, Pi's"
                    ' "!command" apiKey), which the harness runs itself: Claude Code and'
                    " Codex again every 5 minutes by default, Pi before each request."
                    " connect itself runs it only when it calls the gateway, and never"
                    " shows or writes what it prints.",
                )
            ),
            launched(click.argument("harness_args", nargs=-1, type=click.UNPROCESSED)),
        ]
    ):
        if option:
            command = option(command)
    return command


@click.group()
def connect() -> None:
    """Point an agent harness at a Router gateway (System Two)."""


@connect.command("claude-code")
@_options
@click.option(
    "--scope",
    type=click.Choice(["user", "project"]),
    default="user",
    show_default=True,
    help="user: ~/.claude/settings.json ($CLAUDE_CONFIG_DIR). project: .claude/settings.local.json here.",
)
@click.option(
    "--status-line",
    is_flag=True,
    help="Also show in Claude Code's status line which models answered, the last first.",
)
@click.option(
    "--delegate",
    type=click.Choice(["codex"]),
    default=None,
    help="Also let Claude Code hand a task to Codex, which works on its own default"
    " config and login: installs OpenAI's Codex plugin and keeps Claude Code's"
    " variables out of the commands Codex runs. Needs --key-command for a protected"
    " entrypoint, so the gateway key never sits in Claude Code's env.",
)
@click.option(
    "--delegate-source",
    default=hc.CODEX_PLUGIN_SOURCE,
    show_default=True,
    help="Where the Codex plugin installs from with --delegate codex: a"
    " marketplace's owner/repo, Git URL, or a local checkout.",
)
def claude_code(
    router_config,
    base_url,
    serve,
    model,
    api_key_env,
    dry_run,
    undo,
    context_window,
    yes,
    vsr,
    vsr_source,
    check,
    launch,
    worktree,
    harness_home,
    key_command,
    harness_args,
    scope,
    status_line,
    delegate,
    delegate_source,
):
    """Route Claude Code's model calls through the gateway."""
    env = dict(os.environ)
    path = hc.claude_settings_path(scope, Path.cwd(), env)
    where = _check_launch(
        launch,
        harness_args,
        undo,
        status_line,
        check,
        worktree,
        harness_home,
        "claude-code",
        delegate,
    )
    if undo:
        _undo(path.parent, dry_run)
        return
    if delegate:
        _require_clients("claude", "codex")
    gateway, doc = _gateway(router_config, base_url)
    _start_router(gateway, router_config, base_url, serve, dry_run)
    token, from_env = hc.token_from(env, api_key_env)
    login = _caller_login("claude-code", doc, model)
    # a key command gives the key, so the variable may be unset
    _require_key(doc, base_url, from_env, api_key_env, login or key_command, model)
    if login or key_command:
        # the Router presents Claude Code's own login to Anthropic, or Claude Code
        # runs the key command itself, and a gateway token would go in its place
        token, from_env = "", False
    if delegate and from_env:
        # the settings' env reaches every program Claude Code starts: the
        # plugin's Codex, and each command Codex runs
        raise click.ClickException(
            f"--delegate codex would leave the key from ${api_key_env} in Claude"
            " Code's settings env, which reaches Codex and every command it runs."
            " Give Claude Code a command that prints the key instead, such as"
            " --key-command 'pass show vllm-sr/gateway'. Nothing was written."
        )
    # the harness runs the key command in its session, so the probe's run does too
    session = hs.session_env("claude-code", env, harness_home)
    key = _key(
        "claude-code",
        key_command,
        login,
        session,
        where and where.here,
        check or not dry_run,
    )
    live = _from_running_router(router_config, base_url) and bool(
        key or not key_command
    )
    _require_ready(gateway, doc, model, key or token, live, login)
    context_window, notes = _context_window(doc, model, context_window)
    values = hc.claude_env(gateway, model, token, key_command)
    values["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(rc.output_limit(doc, model))
    values, notes = _web_search(path, doc, model, values, notes)
    if context_window:
        values["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(context_window)
    if launch:
        # the key stays off the command line and out of the settings file: Claude
        # Code prints it from the variable its own session inherits
        session_id = hs.session_id()
        own = hs.claude_session_args(harness_args, session_id)
        # the headers that carry the session: Claude Code's own one too, unless
        # it resumes a conversation, which keeps its id
        carried = [hs.SESSION_HEADER]
        if own:
            carried.append(rc.CLAUDE_HEADERS["session"])
        # the settings Claude Code reads where it starts; for a new worktree,
        # those of the checkout it is made from
        headers = hs.claude_headers(session, where.here, session_id)
        launched = {**values, hs.CLAUDE_HEADERS: headers}
        if from_env:
            helper = f"printenv {shlex.quote(api_key_env)}"
            launched = {**launched, hc.TOKEN_KEY: "", hc.KEY_HELPER: helper}
        _launch(
            "claude-code",
            ["claude", *own, *harness_args],
            doc,
            gateway,
            model,
            key or token,
            notes,
            dry_run,
            json.loads(hc.set_json_env("", launched)),
            where,
            session,
            session_id,
            carried,
        )
    # the undo manifest beside the settings records the key too
    keyed = (path, path.parent / hc.MANIFEST) if scope == "project" and from_env else ()
    tracked = [p for p in keyed if hc.tracked_by_git(p, Path.cwd())]
    if tracked:
        raise click.ClickException(
            f"git tracks {tracked[0]}, so the API key would reach its history. Untrack"
            f" it (git rm --cached {tracked[0]}) or connect with --scope user."
        )
    changes = []
    if status_line:
        script, values["statusLine"] = hc.status_line(path)
        changes.append(script)
    changes.append(hc.Change(path, "json-env", values))
    steps = []
    if delegate:
        changes.append(_codex_shell_change(env))
        notes.append(_codex_default_note(env))
        steps = _codex_plugin_steps(env, delegate_source)
    label = f"<${api_key_env}>" if from_env else token
    options, plugin_id, state = _vsr_claude_start(
        env, gateway, doc, vsr, from_env, api_key_env, key_command
    )
    if options and not base_url and not from_env:
        _require_vsr_key(doc, options["runtimeModel"], f"${api_key_env}")
    install = _installs("claude", vsr_source) if options and not plugin_id else []
    plan = _vsr_claude_plan(
        options, plugin_id, install, api_key_env if from_env else None
    )
    secrets = [token] if from_env else [key] if key else []
    if not _run(
        "claude-code",
        changes,
        path.parent,
        label,
        doc,
        dry_run,
        yes,
        notes,
        plan,
        model,
        [shlex.join(argv) for _, _, argv in steps],
        gateway=gateway,
        token=key or token,
    ):
        if check:
            text = _checked_claude_settings("", values, env)
            _check(
                "claude-code",
                lambda private, _: hk.claude_argv(
                    _private(private, "settings.json", text)
                ),
                env,
                secrets,
                written=False,
            )
        return
    if options:
        before = state[0] if state else None
        secret = token if from_env else ""
        _vsr_step(
            lambda: _setup_vsr_claude(
                env, plugin_id, install, options, secret, path.parent, before
            ),
            plan,
        )
    if delegate:
        _install_codex_plugin(env, steps, path.parent)
    if scope == "project":
        for kept in hc.keep_out_of_git([path, path.parent / hc.MANIFEST], Path.cwd()):
            echo(f"Added {kept} to this repository's .git/info/exclude.")
    if from_env:
        warning(f"{path} now holds the API key from ${api_key_env}.")
    if key_command:
        echo(_key_note("claude-code", key_command))
    # a key set to None is one the settings leave out
    owned = [key for key, value in values.items() if value is not None]
    overrides = (
        list(hc.claude_overrides(Path.cwd(), owned, path)) if scope == "user" else []
    )
    # a project file that sets the key itself sends it again, and is warned about below
    if env.get(hc.API_KEY) and all(hc.API_KEY not in keys for _, keys in overrides):
        echo(
            "The ANTHROPIC_API_KEY your shell exports no longer goes to the gateway:"
            " the settings set it empty, and Claude Code takes the settings."
        )
    if overrides:
        for found, keys in overrides:
            warning(
                f"{found} sets {', '.join(keys)}: Claude Code started in this directory"
                f" takes those over {path}. Remove them there, connect here with --scope"
                " project, or start with --launch."
            )
    if not vsr:
        _check_vsr(env, gateway, doc, api_key_env if from_env else None)
    if not context_window:
        echo(
            f"Claude Code does not know {model}, so it assumes a window of its own"
            " (1,000,000 tokens in 2.1.323) and says so at start; --context-window sets"
            " the real window."
        )
    if check:
        # the settings connect wrote, with the check's own mark beside them
        text = _checked_claude_settings(path.read_text(encoding="utf-8"), {}, env)
        _check(
            "claude-code",
            lambda private, _: hk.claude_argv(_private(private, "settings.json", text)),
            env,
            secrets,
        )
    echo("Start a new Claude Code session to use it.")
    if delegate:
        echo("There, /codex:rescue <task> hands a task to Codex.")


@connect.command("codex")
@_options
@click.option(
    "--profile",
    default="vllm-sr",
    show_default=True,
    help="The Codex profile to write.",
)
@click.option(
    "--app",
    is_flag=True,
    help="Write the gateway as the default of Codex's shared config.toml in place"
    " of a profile, since the Codex app reads that file and no profile. This"
    " changes the default for the Codex CLI too; --undo takes it back.",
)
@click.option(
    "--delegate",
    type=click.Choice(["claude-code"]),
    default=None,
    help="Also let Codex ask Claude Code, read-only, through Claude Code's own MCP"
    " server, which answers on Claude Code's own login or key.",
)
@click.option(
    "--delegate-edits",
    is_flag=True,
    help="With --delegate claude-code, also add a skill that hands Claude Code one"
    " task that may edit files: claude -p, which Codex asks to run outside its"
    " sandbox.",
)
def codex(
    router_config,
    base_url,
    serve,
    model,
    api_key_env,
    dry_run,
    undo,
    context_window,
    yes,
    vsr,
    vsr_source,
    check,
    launch,
    worktree,
    harness_home,
    key_command,
    harness_args,
    profile,
    app,
    delegate,
    delegate_edits,
):
    """Route Codex through the gateway, with a profile or (--app) as its default.

    The default is what the Codex app reads, and the Codex CLI without --profile.
    """
    env = dict(os.environ)
    home = hc.codex_home(env)
    if app and launch:
        raise click.UsageError("--launch writes nothing, so it does not take --app")
    if delegate_edits and not delegate:
        raise click.UsageError("--delegate-edits goes with --delegate claude-code")
    where = _check_launch(
        launch,
        harness_args,
        undo,
        check=check,
        worktree=worktree,
        home=harness_home,
        harness="codex",
        delegate=delegate,
    )
    if undo:
        _undo(home, dry_run)
        return
    if delegate:
        _require_clients("claude")
    gateway, doc = _gateway(router_config, base_url)
    _start_router(gateway, router_config, base_url, serve, dry_run)
    token, from_env = hc.token_from(env, api_key_env)
    context_window, notes = _context_window(doc, model, context_window)
    entrypoint = next(
        (
            entry
            for entry in (doc or {}).get("entrypoints") or []
            if matches_entrypoint(entry, model)
        ),
        {},
    )
    review_model, memory_model = (
        (entrypoint.get(key) or "").strip() or None
        for key in ("review_model", "memory_model")
    )
    review_window, review_notes = (
        _context_window(doc, review_model, None) if review_model else (None, [])
    )
    memory_window, memory_notes = (
        _context_window(doc, memory_model, None) if memory_model else (None, [])
    )
    notes += review_notes + memory_notes
    notes += [
        f"Approve for me reviews go to {review_model or model} through the gateway."
        + ("" if review_model else " (session model)"),
        f"Codex memories go to {memory_model or model} through the gateway."
        + ("" if memory_model else " (session model)"),
    ]
    if not review_model and _chatgpt_caller_backend(doc):
        notes.append(_codex_review_hint(model))
    catalog = hc.codex_catalog(
        (
            _json_of(["codex", "debug", "models", "--bundled"], env)
            if shutil.which("codex")
            else None
        ),
        model,
        context_window,
        review_model,
        review_window,
        memory_model,
        memory_window,
    )
    # the entrypoints Codex calls: reviews go to review_model only through the
    # catalog, memories always to memory_model
    login = _caller_login(
        "codex",
        doc,
        model,
        review_model=review_model if catalog else None,
        memory_model=memory_model,
    )
    _require_key(
        doc,
        base_url,
        from_env,
        api_key_env,
        login or key_command,
        model,
        review_model if catalog else None,
        memory_model,
    )
    if login or key_command:
        # the Router presents Codex's own ChatGPT login or API key to OpenAI, or
        # Codex runs the key command itself, and a gateway key would go in its place
        token, from_env = "", False
    # the harness runs the key command in its session, so the probe's run does too
    session = hs.session_env("codex", env, harness_home)
    key = _key(
        "codex", key_command, login, session, where and where.here, check or not dry_run
    )
    live = _from_running_router(router_config, base_url) and bool(
        key or not key_command
    )
    _require_ready(gateway, doc, model, key or token, live, login)
    key_env = api_key_env if from_env else None
    if launch:
        # Codex reads the key from key_env or its command, so it stays off the
        # command line
        overrides = hc.codex_launch_args(
            gateway, model, key_env, context_window, login, key_command, memory_model
        )
        session_id = hs.session_id()
        overrides += hs.codex_headers(session_id)
        _launch(
            "codex",
            ["codex", *overrides, *harness_args],
            doc,
            gateway,
            model,
            key or token,
            notes,
            dry_run,
            catalog or None,
            where,
            session,
            session_id,
            [hs.SESSION_HEADER],
        )
    catalog_name = f"{hc.PROVIDER}-app" if app else profile
    catalog_path = home / f"{catalog_name}.models.json" if catalog else None
    settings = (gateway, model, key_env, context_window, login, catalog_path)
    if app:
        change = hc.codex_app_change(home, *settings, key_command, memory_model)
        notes.append(
            f"--app: {change.path} then sends the Codex app and every codex started"
            " without --profile to the gateway, the Codex CLI included."
        )
        if key_env:
            notes.append(
                f"The Codex app sees ${key_env} only if the environment it starts in"
                " exports it, which an app started from the desktop often does not;"
                " --key-command gives it a command to run instead."
            )
    else:
        change = hc.codex_change(home, profile, *settings, key_command, memory_model)
    changes = [hc.with_claude_mcp(change) if delegate else change]
    if delegate:
        notes.append(
            "Codex asks Claude Code, read-only, through the MCP server claude:"
            " Claude Code's own `claude mcp serve`,"
            " which answers on Claude Code's own login or key ($CLAUDE_CONFIG_DIR,"
            " else ~/.claude). Only its Agent tool is on, approved ahead, and Codex"
            " waits up to 300 seconds for it."
        )
    if delegate_edits:
        changes.append(hc.claude_skill(home))
        notes.append(
            f"The {hc.CLAUDE_SKILL} skill hands Claude Code one task that may edit"
            " files, when you ask for it: Codex runs claude -p once, with edit tools"
            " only for a task that asks for edits, and asks you before it runs the"
            " command outside its sandbox."
        )
    if catalog_path:
        text = json.dumps(catalog, indent=2) + "\n"
        changes.append(hc.Change(catalog_path, "file", {"file": text}))
    options = _vsr_options(gateway, doc) if vsr else None
    if options and key_command:
        warning(_vsr_without_key(api_key_env))
        options = None
    if options and shutil.which("codex") is None:
        warning("vSR is not set up: codex is not on PATH.")
        options = None
    # The Codex hook applies these overrides after reading vsr.json. Keep the
    # listener defaults in the file, but check the target the hook will use.
    runtime_key_env = key_env
    if options:
        runtime_url = env.get("VSR_RUNTIME_URL")
        if runtime_url and not _same_vsr_endpoint(runtime_url, options["runtimeUrl"]):
            runtime_key_env = None
            warning(
                "VSR_RUNTIME_URL selects a different endpoint. If it requires a key,"
                " set $VSR_RUNTIME_TOKEN. The plugin will not use the gateway key."
            )
        elif not base_url and not from_env and not env.get("VSR_RUNTIME_TOKEN"):
            _require_vsr_key(
                doc,
                env.get("VSR_RUNTIME_MODEL") or options["runtimeModel"],
                f"$VSR_RUNTIME_TOKEN or ${api_key_env}",
            )
    install = (
        []
        if not options or _vsr_codex_installed(env)
        else _installs("codex", vsr_source)
    )
    plan = [shlex.join(argv) for argv in install]
    if options:
        # The plugin reads a client key from the named variable. Never store its value in vsr.json.
        # The turn line reads each turn's records from the management API.
        options = {
            **options,
            "runtimeTokenEnv": runtime_key_env,
            "managementUrl": _management_url(gateway, doc),
        }
    if options:
        # the vSR plugin's own settings: connect owns the runtime keys, the rest stays
        changes.append(hc.Change(home / "vsr.json", "json", options))
    secrets = [token] if from_env else [key] if key else []
    # only the catalog sends reviews to the review entrypoint
    reviewer = review_model if catalog else None
    if not _run(
        "codex",
        changes,
        home,
        "",
        doc,
        dry_run,
        yes,
        notes,
        plan,
        model,
        gateway=gateway,
        token=key or token,
    ):
        if check:
            overrides = hc.codex_launch_args(
                gateway,
                model,
                key_env,
                context_window,
                login,
                key_command,
                memory_model,
            )

            def unwritten(private: Path, work: Path) -> list[str]:
                config = list(overrides)
                if catalog:
                    text = json.dumps(catalog, indent=2)
                    found = _private(private, "models.json", text)
                    config += ["-c", f"model_catalog_json={json.dumps(str(found))}"]
                return hk.codex_argv(config, work, bool(reviewer))

            _check(
                "codex",
                unwritten,
                env,
                secrets,
                False,
                reviewer,
                _management_url(gateway, doc),
            )
        return
    vsr_set_up = bool(options) and _vsr_step(
        lambda: [_must(argv, env) for argv in install], plan
    )
    if vsr_set_up:
        runtime_overrides = [
            name for name in ("VSR_RUNTIME_MODEL", "VSR_RUNTIME_URL") if env.get(name)
        ]
        if runtime_overrides:
            success(
                f"vSR: the Codex plugin uses {', '.join(runtime_overrides)}"
                " in preference to its saved settings."
            )
        else:
            success(
                f"vSR: the Codex plugin asks {options['runtimeModel']} at {options['runtimeUrl']}."
            )
    if from_env:
        shared = options and runtime_key_env and not env.get("VSR_RUNTIME_TOKEN")
        reader = "Codex and its vSR plugin read" if shared else "Codex reads"
        echo(f"{reader} the key from ${api_key_env}; keep it set when you start it.")
    if key_command:
        echo(_key_note("codex", key_command))

    for found in hc.codex_model_overrides(Path.cwd()):
        warning(
            f"{found} sets model, which Codex asks for instead of {model} once it trusts"
            " this project. Remove it there, or start with --launch."
        )
    if catalog is None:
        echo(
            f"Codex does not know {model}, so it warns that it falls back to default"
            f" model metadata: this Codex bundles no {hc.CODEX_CATALOG_BASE} entry to"
            " describe it with."
        )
    if not context_window:
        echo(
            f"Codex budgets {model} with a window of its own; --context-window gives"
            " it the gateway's."
        )
    selected = [] if app else ["--profile", profile]
    if check:
        _check(
            "codex",
            lambda _, work: hk.codex_argv(selected, work, bool(reviewer)),
            env,
            secrets,
            True,
            reviewer,
            _management_url(gateway, doc),
        )
    if app:
        warning(
            "The gateway is now Codex's default: the Codex app and codex without"
            " --profile both use it. --undo takes it back."
        )
        # model_catalog_json is read only when Codex starts (0.166)
        echo("Restart the Codex app so it reads the new model catalog.")
    echo(f"Start Codex with: {shlex.join(['codex', *selected])}")
    if vsr_set_up:
        # Trusting a plugin's hooks is the person's consent, so connect says how
        # and never trusts them itself.
        echo(CODEX_HOOK_TRUST)
    if delegate:
        echo(
            "There, ask it to ask Claude Code"
            + (", or to have Claude Code make an edit." if delegate_edits else ".")
        )


# Seconds the status waits for the gateway's basic reply.
STATUS_PROBE_TIMEOUT = 5


@connect.command("status")
@click.option("--json", "as_json", is_flag=True, help="Print the status as JSON.")
def status(as_json):
    """Show what connect manages for each harness now, and whether it still holds.

    Read from the undo records beside Claude Code's settings (user and project),
    in the Codex home, Pi's agent directory, OpenCode's and OpenClaw's
    configuration, each DeepSeek Harness profile, Antigravity's configuration
    and Copilot CLI's home; the gateway gets one short request per connection.
    """
    env = dict(os.environ)
    cwd = Path.cwd()
    places = {
        "claude-code": [
            hc.claude_settings_path(scope, cwd, env).parent
            for scope in ("user", "project")
        ],
        "codex": [hc.codex_home(env)],
        "pi": [hp.agent_dir(env)],
        "opencode": [ho.config_dir(env)],
        "openclaw": [hw.config_path(env).parent],
        # every profile connect may have written, the default one when there is none
        "deepseek-harness": sorted((hd.home(env) / "profiles").glob("*/"))
        or [hd.profile_dir(env, hd.DEFAULT_PROFILE)],
        "antigravity": [ha.config_path(env).parent],
        "copilot-cli": [he.home(he.COPILOT, env)],
    }
    found = []
    for harness, listed in places.items():
        folders = list(dict.fromkeys(folder.resolve() for folder in listed))
        entries = [
            {
                "harness": harness,
                "connected": True,
                "record": str(folder / hc.MANIFEST),
                **entry,
            }
            for folder in folders
            for entry in _connections(folder, cwd)
            if entry["harness"] == harness
        ]
        for entry in entries:
            entry["probe"] = _status_probe(entry, env)
        found += entries or [
            {
                "harness": harness,
                "connected": False,
                "looked_in": [str(folder) for folder in folders],
            }
        ]
    if as_json:
        echo(json.dumps({"connections": found}, indent=2))
    else:
        for entry in found:
            _show_status(entry)
    # a script can tell a gateway that stopped answering from one that answers
    if any(entry.get("probe", {}).get("state") == "failed" for entry in found):
        raise click.exceptions.Exit(1)


@connect.command("sessions")
@click.option("--json", "as_json", is_flag=True, help="Print the sessions as JSON.")
def sessions(as_json):
    """List the sessions --launch started and what is left of their worktrees.

    The newest comes first. For a worktree connect made, the steps that remove
    it are shown, but nothing is removed here. No step is offered while the
    worktree has uncommitted changes or commits on a detached HEAD, the branch
    is not deleted while it has commits no other branch or remote has, and the
    steps say first when the removal deletes files git ignores there. Without
    git on PATH, each session is listed with that state unknown and no step.
    """
    try:
        found = [{**session, "state": hs.state(session)} for session in hs.recorded()]
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    for session in found:
        session["cleanup"] = hs.cleanup(session, session["state"])
    if as_json:
        echo(json.dumps({"sessions": found}, indent=2))
        return
    if not found:
        echo("No sessions: connect <harness> --launch records each one it starts.")
    for session in found:
        heading(f"Session {session['id']}")
        state = hs.describe(session["state"])
        steps = ", then ".join(session["cleanup"])
        _aligned([*hs.rows(session), ("state", state), ("cleanup", steps)])


def _aligned(rows: list[tuple[str, str]]) -> None:
    """Label and value rows, not wrapped, so a path stays whole to copy."""
    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        echo(f"  {label:<{width}}  {value}")


def _connections(folder: Path, cwd: Path) -> list[dict]:
    try:
        return (
            hc.connections(folder, cwd)
            + hp.connections(folder)
            + ho.connections(folder)
            + hw.connections(folder)
            + hd.connections(folder)
            + ha.connections(folder)
            + he.connections(folder)
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise click.ClickException(
            f"cannot read {folder / hc.MANIFEST}: {exc!r}"
        ) from exc


def _status_probe(entry: dict, env: dict[str, str]) -> dict[str, str]:
    """The gateway's basic reply now, sent with the key the harness would send,
    while the harness still sends to the gateway and model connect wrote: a key
    the settings now hold for another gateway never goes to the one recorded."""
    harness, gateway, model = entry["harness"], entry["gateway"], entry["model"]
    if not gateway or not model:
        return {"state": "not probed", "detail": "the record names no gateway or model"}
    if entry["login"] == "own login":
        name = _title(harness)
        return {
            "state": "not probed",
            "detail": f"the gateway answers only on the login {name} itself sends",
        }
    # the file of a Codex (profile or shared config.toml) or Pi connection that
    # says where it sends
    where = {
        "codex": "config.toml",
        "pi": "models.json",
        "opencode": ho.FILE,
        "openclaw": hw.FILE,
        "deepseek-harness": hd.FILE,
        "antigravity": ha.FILE,
        "copilot-cli": he.FILE,
    }.get(harness)
    moved = [
        item["path"]
        for item in entry["files"]
        if where and item["path"].endswith(where) and item["state"] != "as written"
    ]
    if moved:
        return {
            "state": "not probed",
            "detail": f"{moved[0]} no longer holds what connect wrote, so no key is"
            f" sent to {gateway}",
        }
    if entry.get("stored_key"):
        return {"state": "failed", "detail": hp.STORED_KEY}
    if harness == "opencode" and ho.stored_key(env):
        return {"state": "failed", "detail": ho.STORED_KEY}
    key_env = entry.get("key_env")
    if key_env and not env.get(key_env):
        name = _title(harness)
        return {
            "state": "not probed",
            "detail": f"${key_env} is not set, and {name} sends the key from it",
        }
    token = env.get(key_env) if key_env else hc.NO_KEY
    if harness == "antigravity":
        # agy sends the key its configuration holds, which connect wrote there
        token = ha.stored_key(Path(entry["files"][0]["path"])) or hc.NO_KEY
    command = entry.get("key_command")
    if harness == "claude-code":
        # where to, for which model and with which key, from one read of the
        # settings: a token wins over the helper
        recorded = {"ANTHROPIC_BASE_URL": gateway, "ANTHROPIC_MODEL": model}
        keys = dict.fromkeys((*recorded, hc.TOKEN_KEY, hc.KEY_HELPER), "")
        settings = hc.Change(Path(entry["settings"]), "json-env", keys)
        try:
            now = settings.raw(settings.old_text())
        except ValueError:
            now = {}
        if moved := [key for key, value in recorded.items() if now.get(key) != value]:
            return {
                "state": "not probed",
                "detail": f"the settings no longer hold the {' and '.join(moved)}"
                f" connect wrote, so their key is not sent to {gateway}",
            }
        token = now.get(hc.TOKEN_KEY) or ""
        command = None if token else now.get(hc.KEY_HELPER)
        token = token or hc.NO_KEY
    if command:
        try:
            token = hs.key_from(command, env, harness=harness)
        except ValueError as exc:
            return {"state": "failed", "detail": str(exc)}
    result = rc.basic_reply(gateway, harness, model, token, STATUS_PROBE_TIMEOUT)
    if not result.ok:
        return {"state": "failed", "detail": hk.shown(result.detail, [token])}
    return {"state": "ok", "detail": f"model {result.model or 'not reported'}"}


def _delegate(model: str | None, session: str | None) -> str:
    """A memory model as status shows it: the session's, written as its name."""
    if not model:
        return "not set by connect"
    return f"{model} (the session model)" if model == session else model


def _show_status(entry: dict) -> None:
    harness = entry["harness"]
    if not entry["connected"]:
        echo(f"{harness}: not connected (no record in {', '.join(entry['looked_in'])})")
        return
    name = _title(harness)
    codex = harness == "codex"
    where = {
        "claude-code": f"{entry.get('scope')} scope",
        "codex": (
            f"profile {entry.get('profile')}"
            if entry.get("profile")
            else "config.toml, its default"
        ),
        "pi": f"provider {entry.get('provider')}",
        "opencode": f"provider {hc.PROVIDER}",
        "openclaw": f"provider {hc.PROVIDER}",
        "deepseek-harness": f"profile {entry.get('profile')}",
        "antigravity": "gateway mode",
        "copilot-cli": f"shell file {he.FILE}",
    }[harness]
    heading(f"{harness} ({where})")
    window = entry["context_window"]
    # Pi's, with the provider it signed in to
    own = f" ({entry['pi_login']})" if entry.get("pi_login") else ""
    login = {
        "own login": f"{name}'s own login{own}",
        "no key": "no key",
        "gateway key": (
            f"gateway key from ${entry['key_env']}"
            if entry.get("key_env")
            else "gateway key, in the settings"
        ),
        "key command": f"gateway key from the command {entry.get('key_command')}",
    }[entry["login"]]
    rows = [
        ("record", entry["record"]),
        ("gateway", entry["gateway"] or "not recorded"),
        ("model", entry["model"] or "not recorded"),
    ]
    if codex:
        rows += [
            ("review model", entry["review_model"] or "the session model"),
            ("memory model", _delegate(entry["memory_model"], entry["model"])),
        ]
    rows += [
        ("context window", f"{window:,} tokens" if window else "not set"),
        ("login", login),
    ]
    for index, item in enumerate(entry["files"]):
        state = item["state"]
        if item.get("changed"):
            state += f": {', '.join(item['changed'])}"
        rows.append(("files" if index == 0 else "", f"{item['path']}: {state}"))
    # what a harness started in this directory takes over the files above
    trusted = ", once Codex trusts this project" if codex else ""
    for index, item in enumerate(entry.get("overrides") or []):
        label = "overridden here" if index == 0 else ""
        rows.append((label, f"{item['path']} sets {', '.join(item['keys'])}{trusted}"))
    if entry.get("plugins"):
        rows.append(("vSR plugin", ", ".join(entry["plugins"])))
    if delegate := entry.get("delegate"):
        rows.append(("delegates to", _delegation(delegate)))
    probe = entry["probe"]
    rows.append(("gateway now", f"{probe['state']}: {probe['detail']}"))
    # not wrapped, so a path stays whole to copy
    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        echo(f"  {label:<{width}}  {value}")


def _delegation(delegate: dict) -> str:
    if delegate["to"] == "codex":
        by = "connect" if delegate["installed_by_connect"] else "you"
        return f"codex: plugin {delegate['plugin']} (installed by {by})"
    edits = f", edits through the skill {hc.CLAUDE_SKILL}" if delegate["edits"] else ""
    return f"claude-code: MCP server claude, read-only{edits}"


def _chatgpt_caller_backend(doc) -> bool:
    return any(
        ref.get("provider") == "openai"
        and str(ref.get("endpoint", "")).rstrip("/")
        == "https://chatgpt.com/backend-api/codex"
        and (ref.get("auth") or {}).get("credential") == "caller"
        for model in (doc or {}).get("providers", {}).get("models") or []
        for ref in model.get("backend_refs") or []
    )


def _codex_review_hint(model: str) -> str:
    """The config that sends Approve for me reviews to Codex's own reviewer on
    the person's ChatGPT login, for a gateway that already takes that login."""
    return f"""To review with Codex's own reviewer on your ChatGPT login, add this to the Router config:
  entrypoints:
    - model_names: [{model}]
      default: true
      review_model: vllm-sr/review
      # recipe: as before
    - model_names: [vllm-sr/review]
      recipe: review
  recipes:
    - name: review
      decisions:
        - name: review
          priority: 100
          rules: {{}}
          modelRefs: [{{model: codex-auto-review}}]
  providers:
    models:
      - name: codex-auto-review
        provider_model_id: codex-auto-review
        api_format: responses
        backend_refs:
          - name: chatgpt
            provider: openai
            endpoint: https://chatgpt.com/backend-api/codex
            auth: {{credential: caller}}
Any other model the Router serves can review instead."""


def _run(
    harness,
    changes,
    manifest_dir,
    key_label,
    doc,
    dry_run,
    yes,
    notes=(),
    plan=(),
    model=None,
    delegation=(),
    *,
    gateway,
    token,
):
    """Show the changes, check the Router configuration and the gateway, and write;
    False on a dry run, which asks the gateway nothing."""
    heading(f"vllm-sr connect {harness}")
    # what the diffs are worked out from: a file that holds anything else by the
    # time it is written is refused, not merged
    seen = {}
    try:
        for change in changes:
            seen[change.path] = old = hc.read(change.path)
            diff = change.diff(old, change.new_text(old=old or ""), key_label)
            echo(diff or f"{change.path}: no change")
    except ValueError as exc:
        what = (
            "lose what it cannot read back"
            if change.kind == "yaml-entries"
            else "lose its comments or trailing commas"
        )
        kind = "plain YAML" if change.kind == "yaml-entries" else "plain JSON"
        them = "it" if change.kind == "yaml-entries" else "them"
        raise click.ClickException(
            f"{change.path} is not {kind} ({exc}). connect would {what}, so"
            f" remove {them} or edit the file yourself."
        ) from exc
    _check_router(harness, doc, model)
    for note in notes:
        echo(note)
    if plan:
        echo("vSR (System One) beside it, then:")
        for line in plan:
            echo(f"  {line}")
    if delegation:
        echo("So Claude Code can hand a task to Codex, then:")
        for line in delegation:
            echo(f"  {line}")
    if dry_run:
        echo("Dry run: nothing was written.")
        return False
    _probe_or_say_why(gateway, harness, model, token, doc)
    if all(change.old_text() == change.new_text() for change in changes):
        success("Nothing to change: the files already hold these settings.")
        return True
    if not yes and not click.confirm("Write these changes?", default=True):
        raise click.Abort()
    try:
        manifest = hc.apply_changes(changes, manifest_dir, seen)
    except hc.StaleWriteError as exc:
        raise click.ClickException(str(exc)) from exc
    except OSError as exc:
        raise click.ClickException(f"Writing failed: {exc}") from exc
    success(f"Written; undo with --undo (record: {manifest}).")
    return True


def _check_launch(
    launch,
    harness_args,
    undo,
    status_line=False,
    check=False,
    worktree=None,
    home=None,
    harness="",
    delegate=None,
) -> hs.Workspace | None:
    """Refuse options that do not go together, and give the worktree --launch
    starts the harness in: checked to be one, or planned when it is new."""
    if (worktree or home) and not launch:
        flag = "--worktree" if worktree else "--home"
        raise click.UsageError(f"{flag} goes with --launch, which starts the harness")
    if harness_args and not launch:
        raise click.UsageError(
            "arguments after -- go to the harness only with --launch"
        )
    if launch and check:
        raise click.UsageError(
            "--launch starts the harness itself, so it does not take --check"
        )
    if undo and check:
        raise click.UsageError(
            "--undo leaves nothing to check, so it does not take --check"
        )
    if launch and (undo or status_line or delegate):
        flag = "--undo" if undo else "--status-line" if status_line else "--delegate"
        raise click.UsageError(f"--launch writes nothing, so it does not take {flag}")
    if not launch:
        return None
    try:
        return hs.workspace(worktree, harness)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--worktree") from exc


def _key(harness, key_command, login, env, cwd, needed) -> str | None:
    """The key --key-command prints, run with env in cwd as the harness runs it,
    and only when the gateway is probed or the harness checked. It is never shown
    or written."""
    if not key_command:
        return None
    if login:
        raise click.UsageError(
            "--key-command fetches a gateway key, but this gateway takes"
            f" {_title(harness)}'s own login instead."
        )
    if not needed:
        return None
    try:
        return hs.key_from(key_command, env, cwd, harness)
    except ValueError as exc:
        raise click.ClickException(
            f"{exc}, so nothing was written or started."
        ) from exc


def _key_note(harness: str, key_command: str) -> str:
    name = _title(harness)
    setting = (
        hc.KEY_HELPER
        if harness == "claude-code"
        else f"[model_providers.{hc.PROVIDER}.auth]"
    )
    return (
        f"{name} runs {key_command} ({setting}) for the key itself, and again every"
        " 5 minutes by default."
    )


def _vsr_without_key(key_env: str) -> str:
    return (
        "vSR is not set up: its plugin takes a stored key or a variable and cannot"
        f" run --key-command. Connect with ${key_env} in its place to set it up too."
    )


def _checked_claude_settings(text: str, values: dict, env: dict) -> str:
    """Claude Code settings for the check's run: text with values, sending the
    custom headers Claude Code would send and x-vsr-probe, so Router Replay
    records the run as a check and lists no run for it. The settings connect
    writes for normal use never carry it."""
    headers = hs.claude_headers(env, Path.cwd(), rc.PROBE_VALUE, rc.PROBE_HEADER)
    return hc.set_json_env(text, {**values, hs.CLAUDE_HEADERS: headers})


def _private(directory: Path, name: str, text: str) -> Path:
    """A file only its owner can read, in a temporary directory."""
    hc.write_private(directory / name, text)
    return directory / name


def _check(
    harness, argv_for, env, secrets, written=True, review_model=None, management=""
) -> None:
    """Run the harness once on a tiny task through the gateway, in a temporary
    directory, and report each step. argv_for(private, work) gives its command
    line and writes any file it needs into the private directory, which the
    harness does not work in."""
    name = _title(harness)
    heading(f"vllm-sr connect {harness} --check")
    echo(
        f"Runs {name} once on a tiny task through the gateway. This spends a few"
        " short model calls on your login or key."
    )
    with (
        tempfile.TemporaryDirectory(prefix="vllm-sr-check-") as private,
        tempfile.TemporaryDirectory(prefix="vllm-sr-check-") as work,
    ):
        argv = argv_for(Path(private), Path(work))
        rows = hk.run(harness, argv, env, Path(work), secrets, review_model, management)
    fields((row.name, f"{row.state:<13}{row.detail}".rstrip()) for row in rows)
    if any(row.state == "failed" for row in rows):
        raise click.ClickException(
            f"The {name} check failed. "
            + (
                "The changes above stay written: fix what failed and run this"
                " command again, or take them back with --undo."
                if written
                else "Nothing was written."
            )
        )
    success(f"{name} works through the gateway.")


def _web_search(path, doc, model, values, notes) -> tuple[dict, list[str]]:
    """Claude Code's settings values and notes with WebSearch denied when no model
    the entrypoint reaches has a backend that runs Anthropic's or OpenAI's web
    search, since every search would fail, and with the rule taken out again
    once one does, when connect added it. A rule the user wrote stays."""
    served = rc.web_search_served(doc, model)
    text = hc.read(path) or ""
    needs = (
        "an anthropic or anthropic-compatible backend, or a Responses one that"
        " runs OpenAI's web search, one of which web search needs"
    )
    if served is False:
        values = {**values, hc.CLAUDE_DENY: hc.claude_denied(text)}
        return values, [
            *notes,
            f"WebSearch: denied, since no model {model} reaches has {needs}.",
        ]
    denied = set(hc.CLAUDE_DENIED_TOOLS) & set(hc.claude_deny_rules(text))
    if served and denied and hc.claude_denial_owned(path):
        values = {**values, hc.CLAUDE_DENY: hc.claude_denied(text, deny=False)}
        note = (
            f"WebSearch: allowed again, since {model} now reaches a model with"
            f" {needs}, so the deny rule an earlier vllm-sr connect added is taken"
            " out."
        )
        return values, [*notes, note]
    return values, notes


def _context_window(doc, model, given) -> tuple[int | None, list[str]]:
    """The flag, else the window every request for model fits in this
    configuration, with a line on where it came from or why there is none. That
    is the smallest window of the models model can reach, or, when its recipe
    drops the candidates a request no longer fits, the smallest over decisions
    of the window that still leaves the decision the candidates it needs."""
    if given or doc is None:
        return given, []
    groups = rc.entrypoint_candidates(doc, model)
    if not groups:
        return None, [
            f"Context window: the configuration maps {model} to no recipe or model,"
            " so none was read from it."
        ]
    windows = rc.context_windows(doc, [n for names, _ in groups for n in names])
    falls_over = rc.recipe_known_limits(doc, model)
    if falls_over:
        # a candidate without a known window never stays eligible
        groups = [([n for n in names if windows[n]], need) for names, need in groups]
    missing = sorted({n for names, _ in groups for n in names if windows[n] is None})
    if missing or any(len(names) < need for names, need in groups):
        one = len(missing) == 1
        return None, [
            f"Context window: not set: {', '.join(missing) or 'a decision'}, which"
            f" {model} can reach, {'states' if one else 'state'} no"
            f" context_window_size. Set it {'there' if one else 'on each'}, or pass"
            " --context-window."
        ]
    if falls_over:
        window = min(
            sorted((windows[n] for n in names), reverse=True)[need - 1]
            for names, need in groups
        )
        return window, [
            f"Context window: {window:,} tokens, the most every decision still"
            f" serves, since {model}'s recipe moves a long request to the"
            " decision's larger models."
        ]
    window = min(windows[n] for names, _ in groups for n in names)
    return window, [
        f"Context window: {window:,} tokens, "
        + (
            f"the smallest of the {len(windows)} models"
            if len(windows) > 1
            else "that of the one model"
        )
        + f" {model} can reach in this configuration."
    ]


def _launch(
    harness,
    argv,
    doc,
    gateway,
    model,
    token,
    notes,
    dry_run,
    settings=None,
    where=None,
    env=None,
    session_id="",
    carried=(),
):
    """Probe the gateway, then run the harness through it, in where (a new
    worktree made first) with the session environment env (default: this one),
    record the session, and exit with its status."""
    heading(f"vllm-sr connect {harness} --launch")
    _check_router(harness, doc, model)
    for note in notes:
        echo(note)
    found = shutil.which(argv[0])
    if found is None:
        raise click.ClickException(f"{argv[0]} is not on PATH.")
    with tempfile.TemporaryDirectory(prefix="vllm-sr-launch-") as private:
        path = Path(private) / "settings.json"
        if settings is not None:
            # --settings wins over the user's and the project's settings (2.1.323);
            # Codex reads its model catalog from the file an override names
            argv = [
                argv[0],
                *(
                    ["--settings", str(path)]
                    if harness == "claude-code"
                    else ["-c", f"model_catalog_json={json.dumps(str(path))}"]
                ),
                *argv[1:],
            ]
        if where.new:
            echo(f"Creates: {shlex.join(hs.add_argv(where))}")
        echo(f"Starts: {shlex.join(argv)}")
        if dry_run:
            echo("Dry run: nothing was started.")
            raise click.exceptions.Exit(0)
        if settings is not None:
            hc.write_private(path, json.dumps(settings, indent=2))
        _probe_or_say_why(gateway, harness, model, token, doc, starting=True)
        env = dict(os.environ) if env is None else env
        if session_id:
            env = {**env, hs.SESSION_ENV: session_id}
        try:
            if where.new:
                hs.add(where)
            home = hs.home_of(harness, env)
            session = hs.record(session_id, harness, where, home, gateway, model)
        except (OSError, ValueError) as exc:
            raise click.ClickException(f"{exc}, so {argv[0]} was not started.") from exc
        shown = [*hs.rows(session), ("requests", f"{', '.join(carried)}: {session_id}")]
        heading(f"Session {session_id}")
        _aligned(shown)
        child = subprocess.Popen([found, *argv[1:]], cwd=where.path, env=env)

        # Ctrl-C belongs to the harness while it runs, and a closed terminal or a
        # stop reaches it through this process, which outlives it to remove the
        # private directory
        def forward(signum, _frame):
            child.send_signal(signum)

        handlers = {signal.SIGINT: signal.SIG_IGN, signal.SIGHUP: forward}
        handlers[signal.SIGTERM] = forward
        previous = {signum: signal.signal(signum, h) for signum, h in handlers.items()}
        try:
            code = child.wait()
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
    raise click.exceptions.Exit(code)


def _launch_with(
    harness, argv_for, doc, gateway, model, token, notes, dry_run, overlay, home
) -> None:
    """Probe the gateway, then run the harness through it in this directory, with
    overlay over this environment carrying what its settings would, record the
    session, and exit with its status. argv_for(private) gives the command line,
    writing any file it names into a private directory that is removed when the
    harness exits. Nothing of the harness's own is written."""
    heading(f"vllm-sr connect {harness} --launch")
    _check_router(harness, doc, model)
    for note in notes:
        echo(note)
    with tempfile.TemporaryDirectory(prefix="vllm-sr-launch-") as private:
        argv = argv_for(Path(private))
        found = shutil.which(argv[0])
        if found is None:
            raise click.ClickException(f"{argv[0]} is not on PATH.")
        echo(f"Starts: {shlex.join(argv)}")
        if dry_run:
            echo("Dry run: nothing was started.")
            raise click.exceptions.Exit(0)
        _probe_or_say_why(gateway, harness, model, token, doc, starting=True)
        session_id = overlay.get(hs.SESSION_ENV) or hs.session_id()
        env = {**os.environ, **overlay, hs.SESSION_ENV: session_id}
        where = hs.Workspace(Path.cwd())
        try:
            session = hs.record(session_id, harness, where, home, gateway, model)
        except (OSError, ValueError) as exc:
            raise click.ClickException(f"{exc}, so {argv[0]} was not started.") from exc
        heading(f"Session {session_id}")
        _aligned(hs.rows(session))
        child = subprocess.Popen([found, *argv[1:]], cwd=where.path, env=env)

        # as _launch: Ctrl-C belongs to the harness, a stop reaches it through
        # this process, which outlives it to remove the private directory
        def forward(signum, _frame):
            child.send_signal(signum)

        handlers = {signal.SIGINT: signal.SIG_IGN, signal.SIGHUP: forward}
        handlers[signal.SIGTERM] = forward
        previous = {signum: signal.signal(signum, h) for signum, h in handlers.items()}
        try:
            code = child.wait()
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
    raise click.exceptions.Exit(code)


def _from_running_router(router_config: Path, base_url: str | None) -> bool:
    """Whether connect reads the configuration from the local Router that runs
    now: no --base-url, and no --config given or found here."""
    given = click.get_current_context().get_parameter_source("router_config")
    explicit = given not in (None, click.core.ParameterSource.DEFAULT)
    return not base_url and not explicit and not router_config.is_file()


def _running_router() -> tuple[str, dict]:
    """The local Router's gateway and the configuration it serves now, read
    through its management API as vllm-sr config get reads it."""
    client = RouterManagementClient(timeout=10)
    try:
        doc = client.get_config().payload
    except RouterManagementError as exc:
        raise click.ClickException(
            f"There is no config.yaml here, and no local Router answers ({exc})."
            " Start one with vllm-sr serve --recipe <ID or link>, bind its models in"
            " the Dashboard, then run this again; or name a configuration with"
            " --config, or a gateway with --base-url."
        ) from exc
    listeners = [
        one for one in (doc or {}).get("listeners") or [] if isinstance(one, dict)
    ]
    if not isinstance(doc, dict) or not listeners:
        raise click.ClickException(
            f"The local Router at {client.base_url} serves no listener to connect to."
        )
    host, port = _listener_host_port(listeners[0])
    scheme = "https" if listeners[0].get("tls") else "http"
    return f"{scheme}://{host}:{port}", doc


def _require_ready(gateway, doc, model, token, live, login=False) -> None:
    """Refuse a Router that cannot serve every decision a request for model can
    take: one still in setup, a decision with no model bound, and, live, one whose
    bound models all fail a basic reply now. A decision that answers by itself,
    as a block does, needs none. Nothing has been written when this refuses."""
    if doc is None:
        return
    dashboard = resolve_runtime_stack().dashboard_url
    if isinstance(doc.get("setup"), dict):
        raise click.ClickException(
            f"The Router at {gateway} is still in setup. Bind each decision's models"
            f" in the Dashboard ({dashboard}), activate them, then run this again."
            " Nothing was written."
        )
    bindings = rc.decision_bindings(doc, model)
    unbound = [b.name for b in bindings if not b.models and not b.answers_itself]
    if unbound:
        raise click.ClickException(
            f"{_how_many(unbound, bindings, model)} no model bound: {', '.join(unbound)}."
            f" Bind {'it' if len(unbound) == 1 else 'them'} in the Dashboard"
            f" ({dashboard}), or in the configuration, then run this again. Nothing"
            " was written."
        )
    if not live:
        return
    if login:
        echo(
            "Decisions: not checked one by one, since the gateway answers only on the"
            " harness's own login."
        )
        return
    needed = [b for b in bindings if not b.answers_itself]
    replies = rc.model_replies(
        gateway, sorted({m for b in needed for m in b.models}), token
    )
    refused = [r for r in replies.values() if "model_not_allowed" in r.detail]
    if replies and len(refused) == len(replies):
        echo(
            "Decisions: not checked one by one, since the gateway's listener does not"
            " take a model's own name; the probes below go through the entrypoint."
        )
        return
    dead = [b for b in needed if not any(replies[m].ok for m in b.models)]
    if dead:
        lines = [
            f"- {b.name}: "
            + "; ".join(
                f"{m}: {hk.shown(replies[m].detail, [token])}" for m in b.models
            )
            for b in dead
        ]
        raise click.ClickException(
            f"{_how_many(dead, bindings, model)} no model that answers now:\n"
            + "\n".join(lines)
            + f"\nFix {'its' if len(dead) == 1 else 'their'} models in the Dashboard"
            f" ({dashboard}), or bind others, then run this again. Nothing was"
            " written."
        )
    which = (
        f"the one decision {model} can take has"
        if len(needed) == 1
        else f"each of the {len(needed)} decisions {model} can take has"
    )
    success(f"Decisions: {which} a model that answers.")


def _how_many(some: list, bindings: list, model: str) -> str:
    """How many of the decisions model can take some holds, as a sentence's
    subject and verb: "2 of the 21 decisions vllm-sr/auto can take have"."""
    if len(some) == len(bindings) == 1:
        return f"The one decision {model} can take has"
    if len(some) == len(bindings):
        return f"All {len(some)} decisions {model} can take have"
    verb = "has" if len(some) == 1 else "have"
    return f"{len(some)} of the {len(bindings)} decisions {model} can take {verb}"


def _gateway(router_config: Path, base_url: str | None) -> tuple[str, dict | None]:
    """The gateway's origin, from --base-url or the configuration's first listener,
    and the configuration when there is one to check: the file, or, with none here
    and no --config, the one the local Router serves now."""
    gateway = None
    doc = None
    if _from_running_router(router_config, base_url):
        gateway, doc = _running_router()
    elif router_config.is_file():
        try:
            doc = yaml.safe_load(router_config.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise click.ClickException(f"cannot read {router_config}: {exc}") from exc
        # A management API response already contains the Router's names. Only
        # a file on this host may refer to this process's environment.
        doc = with_local_entrypoints(doc)
        for listener in doc.get("listeners") or []:
            if not isinstance(listener, dict):
                continue
            native = (listener.get("apis") or {}).get("systemone")
            if isinstance(native, dict) and "models" in native:
                native["models"] = local_model_names(native["models"])
    try:
        for index, listener in enumerate((doc or {}).get("listeners") or []):
            reject_listener_keys(listener, f"listeners[{index}]")
        if gateway is None:
            gateway = resolve_chat_base_url(
                config_path=str(router_config), target=None, base_url=base_url
            )
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    return gateway, doc


def _start_router(
    gateway: str, router_config: Path, base_url, serve: bool, dry_run: bool
) -> None:
    """Start the Router from the configuration with vllm-sr serve when nothing
    answers at its first listener; a gateway named by --base-url is never started.
    It starts the images this machine has, pulling only those it lacks, so a
    locally built image serves as it is; vllm-sr serve pulls newer ones."""
    if not serve or base_url or not router_config.is_file() or _answers(gateway):
        return
    command = (
        f"vllm-sr serve --config {shlex.quote(str(router_config))}"
        f" --image-pull-policy {IMAGE_PULL_POLICY_IF_NOT_PRESENT}"
    )
    if dry_run:
        echo(f"Router: nothing answers at {gateway}; would start it with {command}.")
        return
    echo(f"Router: nothing answers at {gateway}; starting it with {command}.")
    click.get_current_context().invoke(
        runtime.serve,
        config=str(router_config),
        image_pull_policy=IMAGE_PULL_POLICY_IF_NOT_PRESENT,
    )


def _answers(gateway: str) -> bool:
    """Whether anything accepts a connection at the gateway's host and port."""
    url = urllib.parse.urlsplit(gateway)
    port = url.port or (443 if url.scheme == "https" else 80)
    try:
        with socket.create_connection((url.hostname, port), timeout=2):
            return True
    except OSError:
        return False


def _require_key(
    doc, base_url, from_env, api_key_env, login, model, *other_models
) -> None:
    """Do not install a placeholder for a protected local alias."""
    if (
        base_url
        or from_env
        or login
        or not any(
            requires_client_key(doc, name) for name in (model, *other_models) if name
        )
    ):
        return
    raise click.ClickException(
        f"The entrypoint takes an API key and ${api_key_env} is not set. Export it"
        " (or name another variable with --api-key-env) and run this again."
    )


def _check_router(harness: str, doc: dict | None, model: str | None = None) -> None:
    if doc is None:
        echo("Router configuration: not checked (pass --config to check it).")
        return
    findings = rc.check_router_config(doc, harness, model)
    if not findings:
        success(f"Router configuration: has what {harness} needs.")
        return
    warning(
        f"The Router configuration lacks what {harness} needs; add (not changed here):"
    )
    for finding in findings:
        echo(f"- {finding.need}")
        echo("  " + finding.snippet.replace("\n", "\n  "))


# vSR beside the agent (System One): the plugin, from this repository's marketplace.
VSR_PLUGIN = "vsr@vllm-sr"
# Codex 0.166 runs a plugin's hooks only once a person trusted them in its terminal
# UI, and codex exec skips untrusted hooks without a word.
CODEX_HOOK_TRUST = (
    "There, trust the vSR hooks once when Codex says they are new or changed"
    " (Trust all and continue, or Review hooks), and again after a plugin update."
    " Until then Codex runs none of them, codex exec included, which never asks:"
    " no guard before a command, no redact or shield on its output, no turn line"
    " and no tool timing in the run view."
)


def _installs(harness_cli: str, source: str) -> list[list[str]]:
    """The commands that add the marketplace and install the plugin, in the agent's
    own CLI (Claude Code says install, Codex add)."""
    verb = "install" if harness_cli == "claude" else "add"
    return [
        [harness_cli, "plugin", "marketplace", "add", source],
        [harness_cli, "plugin", verb, VSR_PLUGIN],
    ]


def _vsr_step(step, plan: list[str]) -> bool:
    """Run a vSR step after the gateway settings are written, and whether it ran; a
    failure leaves those in place and says what to run by hand."""
    try:
        step()
    except click.ClickException as exc:
        warning(f"vSR is not set up: {exc.message}")
        for line in plan:
            echo(f"  {line}")
        return False
    return True


def _vsr_codex_installed(env: dict[str, str]) -> bool:
    found = _json_of(["codex", "plugin", "list", "--json"], env) or {}
    return any(
        str(p.get("pluginId", "")).startswith("vsr@") and p.get("enabled")
        for p in found.get("installed") or []
    )


def _vsr_claude_start(env, gateway, doc, vsr, from_env, key_env, key_command=None):
    """The runtime options to set, the installed plugin's id, and its current state,
    or no options with a line saying why vSR is left out. Read before anything is
    written, so a plugin that cannot be read or that holds a token is left alone."""
    options = _vsr_options(gateway, doc) if vsr else None
    if options and key_command:
        warning(_vsr_without_key(key_env))
        return None, None, None
    if options and shutil.which("claude") is None:
        warning("vSR is not set up: claude is not on PATH.")
        return None, None, None
    plugin_id = _vsr_plugin_id(env) if options else None
    try:
        state = _plugin_state(env, plugin_id) if options and plugin_id else None
    except click.ClickException as exc:
        warning(f"vSR is not set up: {exc.message}")
        return None, None, None
    if state and not from_env and "runtimeToken" in state[1]:
        # Claude Code cannot clear a stored token, and the plugin sends it to any URL
        warning(
            f"vSR is not set up: {plugin_id} holds a runtime token from before, which"
            f" it would send to {options['runtimeUrl']}. Set ${key_env} to this"
            f" entrypoint's key, or remove the token with /plugin configure {plugin_id}."
        )
        return None, None, None
    if options and (state is None or "managementUrl" in state[0]):
        # each tool call's timing goes to the Router's run view; a plugin from
        # before that has no such option
        options = {**options, "managementUrl": _management_url(gateway, doc)}
    return options, plugin_id, state


def _same_vsr_endpoint(override: str, configured: str) -> bool:
    """Compare runtime endpoints without resolving names or exposing URL parameters."""

    def endpoint(value: str):
        url = urllib.parse.urlsplit(value)
        host = url.hostname
        if host in ("127.0.0.1", "::1"):
            host = "localhost"
        port = (
            url.port if url.port is not None else (443 if url.scheme == "https" else 80)
        )
        return url.scheme, host, port, url.path.rstrip("/")

    try:
        return endpoint(override) == endpoint(configured)
    except ValueError:
        raise click.ClickException("Invalid VSR_RUNTIME_URL.") from None


def _require_vsr_key(doc: dict | None, model: str, key_sources: str) -> None:
    """Refuse a protected local System One alias when no plugin key is available."""
    if requires_client_key(doc, model, "systemone"):
        raise click.ClickException(
            f"The vSR plugin needs a key for System One model {model}. "
            f"Set {key_sources} or use --no-vsr to skip plugin setup."
        )


def _vsr_options(gateway: str, doc: dict | None) -> dict[str, str] | None:
    """The runtime the vSR plugin asks: this listener's System One, or None when it
    publishes no model."""
    # the listener the gateway URL names, which --base-url may set to any of them
    models = rc.system_one_models(doc, gateway)
    if not models:
        echo(
            "System One: this listener publishes no model (listeners[].systemone), so"
            " vSR is not set up."
        )
        return None
    return {
        "runtimeUrl": f"{gateway.rstrip('/')}/v1/decisions",
        "runtimeModel": models[0],
    }


def _management_url(gateway: str, doc: dict | None) -> str:
    """The Router management API beside the gateway, as `vllm-sr serve` publishes
    it: the gateway's host at the configured management port, 8080 by default,
    moved by the stack's port offset like the listener."""
    port = _configured_management_port(doc or {})
    host = urllib.parse.urlsplit(gateway).hostname or "localhost"
    host = f"[{host}]" if ":" in host else host
    return f"http://{host}:{port + resolve_runtime_stack().port_offset}"


def _vsr_claude_plan(options, plugin_id, install, key_env) -> list[str]:
    """What vSR's setup runs for Claude Code, as shown before it runs (the key named,
    never shown)."""
    if not options:
        return []
    shown = {
        **_claude_vsr_values(options),
        **({"runtimeToken": f"<${key_env}>"} if key_env else {}),
    }
    configure = f"claude plugin configure {plugin_id or VSR_PLUGIN} --values-stdin"
    return [*map(shlex.join, install), f"{configure} <<< '{json.dumps(shown)}'"]


def _claude_vsr_values(options: dict[str, str]) -> dict[str, str]:
    # a remote runtime, and the router app off: the gateway picks each call's model
    return {"runtime": "remote", **options, "router": "false"}


def _setup_vsr_claude(env, plugin_id, install, options, token, manifest_dir, before):
    """Install the plugin when it is missing and set its runtime through Claude Code's
    own command, which keeps the token in its credential store. --undo puts back the
    options it changed; the token stays."""
    for argv in install:
        _must(argv, env)
    plugin_id = plugin_id or VSR_PLUGIN
    configure = ["claude", "plugin", "configure", plugin_id]
    if before is None:
        before = _plugin_state(env, plugin_id)[0]
    values = _claude_vsr_values(options)
    secret = {"runtimeToken": token} if token else {}
    _must([*configure, "--values-stdin"], env, json.dumps({**values, **secret}))
    hc.record_plugin(manifest_dir, plugin_id, before, values)
    success(
        f"vSR: {plugin_id} asks {options['runtimeModel']} at {options['runtimeUrl']}."
    )


def _must(argv: list[str], env: dict[str, str], stdin: str | None = None) -> None:
    try:
        subprocess.run(argv, env=env, input=stdin, text=True, check=True, timeout=120)
    except subprocess.CalledProcessError as exc:
        raise click.ClickException(
            f"{shlex.join(argv)} exited with status {exc.returncode}"
        ) from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise click.ClickException(f"{shlex.join(argv)} failed: {exc}") from exc


def _check_vsr(
    env: dict[str, str], gateway: str, doc: dict | None, key_env: str | None = None
) -> None:
    """With the vSR plugin installed, its router app should leave model choice to the
    gateway, and it can ask the System One the same listener serves. key_env names
    the variable holding a key accepted by the System One entrypoint."""
    plugin = _vsr_plugin(env)
    if plugin is None:
        return
    inputs = plugin.get("inputs") or {}
    # a boolean option may come back as false or "false"
    if str(inputs.get("router", True)).lower() != "false":
        warning(
            "The vSR plugin's router app is on. Turn it off so the plugin and the gateway"
            " do not both choose a subagent's model: run /vsr router off in Claude Code."
            " This also stops its escalate app from moving the next subagent up a model."
        )
    published = rc.system_one_models(doc, gateway)
    decisions = gateway + "/v1/decisions"
    if published and inputs.get("runtimeUrl") != decisions:
        values = json.dumps(
            {"runtime": "remote", "runtimeUrl": decisions, "runtimeModel": published[0]}
        )
        # the shell fills in the key, so it is never printed here
        feed = (
            f'printf \'{values[:-1].replace("%", "%%")}, "runtimeToken": "%s"}}\''
            f' "${key_env}"'
            if key_env
            else f"echo '{values}'"
        )
        echo(
            f"This listener also serves System One ({', '.join(published)}). To let vSR"
            f" ask it instead of {inputs.get('runtimeUrl') or 'its own runtime'}, run:\n"
            f"  {feed} | claude plugin configure vsr@vllm-sr --values-stdin"
        )


def _vsr_plugin_id(env: dict[str, str]) -> str | None:
    """The enabled vSR plugin's id (vsr@<marketplace>), or None."""
    claude = shutil.which("claude")
    listed = _json_of([claude, "plugin", "list", "--json"], env) if claude else None
    return next(
        (
            p.get("id")
            for p in listed or []
            if str(p.get("id", "")).startswith("vsr@") and p.get("enabled")
        ),
        None,
    )


def _vsr_plugin(env: dict[str, str]) -> dict | None:
    plugin_id = _vsr_plugin_id(env)
    if plugin_id is None:
        return None
    return _json_of(["claude", "plugin", "configure", plugin_id, "--json"], env) or {}


def _plugin_state(
    env: dict[str, str], plugin_id: str
) -> tuple[dict[str, str], set[str]]:
    """A plugin's option values as strings, and the options set at all; an option
    never set reads as its default, since `inputs` gives an unset string as empty.
    Fails rather than guess, since --vsr and --undo record and restore these."""
    found = _json_of(["claude", "plugin", "configure", plugin_id, "--json"], env)
    if not isinstance(found, dict) or not isinstance(found.get("inputs"), dict):
        raise click.ClickException(
            f"claude plugin configure {plugin_id} --json gave no options, so the"
            " plugin's settings were left as they were."
        )
    inputs, configured = found["inputs"], set(found.get("configured") or ())
    schema = found.get("schema") or {}
    values = {
        key: value if key in configured else schema.get(key, {}).get("default", value)
        for key, value in inputs.items()
    }
    strings = {
        k: str(v).lower() if isinstance(v, bool) else str(v) for k, v in values.items()
    }
    return strings, configured


def _require_clients(*names: str) -> None:
    """Refuse --delegate before anything is written when a client it needs is
    missing: each runs the other through its own command."""
    for name in names:
        if shutil.which(name) is None:
            raise click.ClickException(
                f"--delegate needs {name}, which is not on PATH. Nothing was written."
            )


def _claude_listed(env: dict[str, str], kind: str) -> set[str]:
    """The plugins (by id) or marketplaces (by name) Claude Code has."""
    argv = ["claude", "plugin", *(["marketplace"] if kind == "marketplaces" else [])]
    listed = _json_of([*argv, "list", "--json"], env)
    field = "id" if kind == "plugins" else "name"
    return {str(e.get(field)) for e in listed or [] if isinstance(e, dict)}


def _codex_plugin_steps(env: dict[str, str], source: str) -> list[tuple]:
    """What installs OpenAI's Codex plugin in Claude Code's own CLI: each step's
    kind and name, as recorded for --undo, and its command; none when it is there."""
    if hc.CODEX_PLUGIN in _claude_listed(env, "plugins"):
        return []
    steps = [
        ("plugins", hc.CODEX_PLUGIN, ["claude", "plugin", "install", hc.CODEX_PLUGIN])
    ]
    if hc.CODEX_MARKETPLACE not in _claude_listed(env, "marketplaces"):
        add = ["claude", "plugin", "marketplace", "add", source]
        steps.insert(0, ("marketplaces", hc.CODEX_MARKETPLACE, add))
    return steps


def _install_codex_plugin(env, steps, manifest_dir: Path) -> None:
    """Install the Codex plugin after the settings are written, recording each
    step that ran; a failure leaves the settings and says what to run."""
    for index, (kind, name, argv) in enumerate(steps):
        try:
            _must(argv, env)
        except click.ClickException as exc:
            warning(f"The Codex plugin is not installed: {exc.message}. Run:")
            for _, _, left in steps[index:]:
                echo(f"  {shlex.join(left)}")
            return
        hc.record_install(manifest_dir, kind, name)
    success(f"{hc.CODEX_PLUGIN} hands Claude Code's tasks to Codex.")


def _codex_shell_change(env: dict[str, str]) -> hc.Change:
    try:
        return hc.codex_shell_change(hc.codex_home(env))
    except ValueError as exc:
        raise click.ClickException(
            f"{hc.codex_home(env) / 'config.toml'} cannot get the shell setting"
            f" --delegate codex adds: {exc}. Nothing was written."
        ) from exc


def _codex_default_note(env: dict[str, str]) -> str:
    """Where the Codex the plugin runs sends its model calls: the plugin runs it
    with Codex's default config, never a profile."""
    gateway = hc.codex_default_gateway(hc.codex_home(env))
    if gateway:
        return (
            f"Codex's default config sends to {gateway}, so the Codex the plugin"
            " runs works there, on Codex's own key or login."
        )
    return (
        "The Codex plugin runs codex with no profile, and Codex's default"
        f" config ({hc.codex_home(env) / 'config.toml'}) sends to no vLLM-SR gateway,"
        " so Codex works on its own login, if it has one. Run vllm-sr connect codex"
        " --app to send it through a gateway."
    )


def _json_of(argv: list[str], env: dict[str, str]):
    try:
        result = subprocess.run(
            argv, capture_output=True, text=True, timeout=30, env=env, check=False
        )
        return json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return None


def _caller_login(harness: str, doc: dict | None, model: str, **called) -> bool:
    """Whether the gateway presents the harness's own login upstream for model
    or another entrypoint the harness calls, given in called by its setting
    (Codex's review_model and memory_model). A gateway that presents another
    provider's login for one of them refuses every call to it, so nothing is
    written for it."""
    name, own = _title(harness), _own_login(harness)
    login = False
    for setting, entrypoint in {None: model, **called}.items():
        provider = rc.caller_provider(doc, entrypoint) if entrypoint else None
        if provider is not None and provider != own:
            reached = (
                f" for {entrypoint}, the {setting} of {model}," if setting else ","
            )
            calls = "every call to it" if setting else "every call"
            sends, fix = (
                (f"sends its {own} login", f"whose caller backends name {own}")
                if own
                else ("sends no login of its own", "that takes a key")
            )
            raise click.ClickException(
                f"The gateway presents each client's own {provider} login upstream"
                f"{reached} and {name} {sends}, so {calls} would be refused. Point"
                f" {name} at a gateway {fix}. Nothing was written."
            )
        login = login or provider == own
    return login


def _probe_or_say_why(gateway, harness, model, token, doc, starting=False) -> None:
    if rc.caller_provider(doc, model) is not None:
        echo(
            f"Not probed: the gateway answers only on the login {_title(harness)}"
            " itself sends, which this command does not hold."
        )
        return
    _probe(gateway, harness, model, token, starting)


def _probe(
    gateway: str, harness: str, model: str, token: str, starting: bool = False
) -> None:
    """A basic reply, then a streamed tool loop, each on its own line."""
    for result in rc.probe_gateway(gateway, harness, model, token):
        if not result.ok:
            raise click.ClickException(
                f"{result.name}: failed. {result.detail}\n"
                + (f"{harness} was not started" if starting else "Nothing was written")
                + ": fix what failed and run this command again."
            )
        report = success if result.tested else warning
        report(
            f"{result.name}: {'ok' if result.tested else 'not tested'}"
            f" (model {result.model or 'not reported'}; {result.detail})"
        )
        for note in result.warnings:
            echo(
                textwrap.fill(
                    f"note: {note}",
                    output_width(),
                    initial_indent="  ",
                    subsequent_indent="    ",
                )
            )


def _undo(manifest_dir: Path, dry_run: bool = False) -> None:
    env = dict(os.environ)
    # One plan, which a dry run prints and --undo carries out, so the two agree.
    # Every plugin is read before anything is undone, so a failed read keeps the
    # record: the options to set back, then what connect installed, the plugins
    # before their marketplace, each only while Claude Code still has it.
    steps = [
        (
            "restore",
            "restored",
            f"{plugin_id}: {', '.join(sorted(back))}",
            ["claude", "plugin", "configure", plugin_id, "--values-stdin"],
            json.dumps(back),
        )
        for plugin_id, back in hc.plugin_undo(
            manifest_dir, lambda one: _plugin_state(env, one)[0]
        )
        if back
    ]
    added = hc.installed(manifest_dir)
    if added and shutil.which("claude") is None:
        raise click.ClickException(
            "connect installed a Claude Code plugin here, and claude is not on PATH"
            " to remove it, so nothing was undone."
        )
    removing = (("plugins", ["uninstall"]), ("marketplaces", ["marketplace", "remove"]))
    for kind, verb in removing:
        listed = _claude_listed(env, kind) if added.get(kind) else set()
        steps += [
            ("remove", "removed", name, ["claude", "plugin", *verb, name], None)
            for name in added.get(kind, [])
            if name in listed
        ]
    for would, did, what, argv, stdin in steps:
        if dry_run:
            echo(f"would {would} {what}")
            continue
        _must(argv, env, stdin)
        echo(f"{did} {what}")
    try:
        for line in hc.undo_changes(manifest_dir, write=not dry_run):
            echo(line)
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    if dry_run:
        echo("Dry run: nothing was undone.")
        return
    success("Undone.")

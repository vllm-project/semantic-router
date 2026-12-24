"""Runtime-oriented Click command entrypoints."""

from __future__ import annotations

import os
import webbrowser
from collections.abc import Callable
from pathlib import Path

import click

from cli.bootstrap import (
    ensure_bootstrap_workspace,
    is_setup_mode_config,
)
from cli.commands.common import exit_with_logged_error
from cli.commands.runtime_config_mutation import (
    ALGORITHM_OVERRIDE_TYPES,
)
from cli.commands.runtime_config_mutation import (
    inject_algorithm_into_config as _inject_algorithm_into_config,
)
from cli.commands.runtime_help import SERVE_HELP
from cli.commands.runtime_mode_config import (
    MODE_HELP,
    removed_runtime_profile,
    validate_model_options,
)
from cli.commands.runtime_recipe import (
    KUBERNETES_MESSAGE,
    finish_recipe_serve,
    prepare_recipe,
    recipe_marker_hook,
)
from cli.commands.runtime_serve_config import (
    _prepare_effective_serve_config,
)
from cli.commands.runtime_support import (
    append_passthrough_env_vars,
    apply_container_runtime_override,
    apply_runtime_mode_env_vars,
    configure_recipe_env_bindings,
    configure_runtime_override_env_vars,
    log_bootstrap_result,
    validate_setup_mode_flags,
)
from cli.commands.serve_options import (
    GroupedServeCommand,
    explicit,
    reject_envoy_options,
    reject_misplaced_options,
    resolve_container_runtime,
)
from cli.consts import (
    DEFAULT_IMAGE_PULL_POLICY,
    HEALTH_CHECK_TIMEOUT,
    IMAGE_PULL_POLICY_ALWAYS,
    IMAGE_PULL_POLICY_IF_NOT_PRESENT,
    IMAGE_PULL_POLICY_NEVER,
    SUPPORTED_CONTAINER_RUNTIMES,
    VLLM_SR_CONTAINER_IMAGE_DEFAULT,
)
from cli.container_cli import container_status
from cli.container_run_command import RESTART_POLICIES, RESTART_POLICY_ENV
from cli.deployment_backend import (
    DEFAULT_TARGET,
    TARGET_DOCKER,
    TARGET_KUBERNETES,
    VALID_TARGETS,
    resolve_target,
)
from cli.execution_platform import (
    PLATFORMS,
    device_ordinals,
    placement_devices,
    resolve_execution_platform,
    runtime_gpu_environment,
)
from cli.gateway_mode import (
    GATEWAY_HELP,
    VALID_GATEWAYS,
    apply_gateway_mode,
    log_gateway_mode,
    resolve_gateway,
)
from cli.instance_paths import engine_workspace_directory
from cli.runtime_lifecycle import validate_startup_timeout
from cli.runtime_stack import resolve_runtime_stack
from cli.terminal import (
    echo,
    fields,
    heading,
    progress,
    quiet_logs,
    set_quiet_logs,
    success,
)
from cli.utils import get_logger

log = get_logger(__name__)


def inject_algorithm_into_config(config_path: Path, algorithm: str) -> Path:
    return _inject_algorithm_into_config(config_path, algorithm)


TARGET_HELP = (
    f"Deployment target: {', '.join(VALID_TARGETS)} (default: {DEFAULT_TARGET})"
)

RUNTIME_HELP = (
    f"Container runtime: {', '.join(SUPPORTED_CONTAINER_RUNTIMES)}. "
    "Equivalent to setting CONTAINER_RUNTIME=<runtime>."
)
OLD_RUNTIME_HELP = "Old name of --container-runtime, for this release only."


def _container_runtime_options(command):
    """--container-runtime, and the hidden --runtime spelling it replaced."""
    command = click.option(
        "--runtime",
        type=click.Choice(SUPPORTED_CONTAINER_RUNTIMES, case_sensitive=False),
        default=None,
        hidden=True,
        help=OLD_RUNTIME_HELP,
    )(command)
    return click.option(
        "--container-runtime",
        type=click.Choice(SUPPORTED_CONTAINER_RUNTIMES, case_sensitive=False),
        default=None,
        help=RUNTIME_HELP,
    )(command)


def _build_backend(target: str | None, **k8s_kwargs):
    """Instantiate the deployment backend for *target*."""
    resolved = resolve_target(target)
    if resolved == TARGET_KUBERNETES:
        from cli.k8s_backend import K8sBackend  # noqa: PLC0415

        return K8sBackend(**{k: v for k, v in k8s_kwargs.items() if v is not None})

    from cli.container_backend import ContainerBackend  # noqa: PLC0415

    return ContainerBackend()


def _resolve_serve_config(
    config: str,
    resolved_target: str,
    *,
    announce: bool = True,
) -> tuple[Path, bool]:
    """Resolve one user-owned config or bootstrap the local Dashboard workspace.

    Without *announce*, a bootstrapped workspace is the CLI's own and is not reported.
    """

    if resolved_target != TARGET_DOCKER:
        config_path = Path(config).expanduser()
        if not config_path.is_file():
            raise ValueError(
                "Kubernetes deployment requires an existing complete --config; "
                "empty-directory Dashboard setup is supported only by local Docker"
            )
        if is_setup_mode_config(config_path):
            raise ValueError(
                "Kubernetes deployment does not support Dashboard setup-mode "
                "configs; complete the config locally or provide a canonical config"
            )
        return config_path, False
    bootstrap = ensure_bootstrap_workspace(Path(config))
    if announce:
        log_bootstrap_result(config, bootstrap)
    return bootstrap.config_path, bootstrap.setup_mode


def _platform_hint(platform: str | None) -> str:
    return (
        (platform or "").strip()
        or os.getenv("VLLM_SR_PLATFORM", "").strip()
        or os.getenv("DASHBOARD_PLATFORM", "").strip()
    ).lower()


def _deploy_serve_backend(
    *,
    resolved_target: str,
    config_path: Path,
    effective_config_path: Path,
    effective_config_document: dict[str, object] | None,
    runtime_lock,
    env_vars: dict[str, str],
    namespace: str | None,
    context: str | None,
    profile: str | None,
    chart_dir: str | None,
    image: str | None,
    router_image: str | None,
    envoy_image: str | None,
    dashboard_image: str | None,
    image_pull_policy: str,
    minimal: bool,
    readonly: bool,
    startup_timeout: int | None,
    gateway: str,
    platform: str,
    observability: bool | None,
    backend=None,
) -> None:
    """Deploy one prepared runtime; *minimal* leaves the Dashboard out.

    *observability* ``None`` lets a Helm profile decide the observability stack.
    """

    backend = backend or _build_backend(
        resolved_target,
        namespace=namespace,
        context=context,
        profile=profile,
        chart_dir=chart_dir,
    )
    backend.deploy(
        config_file=str(effective_config_path.absolute()),
        source_config_file=str(config_path.absolute()),
        runtime_config_file=str(effective_config_path.absolute()),
        runtime_config_lock=runtime_lock,
        config_document=effective_config_document,
        env_vars=env_vars,
        image=image,
        router_image=router_image,
        envoy_image=envoy_image,
        dashboard_image=dashboard_image,
        pull_policy=image_pull_policy if resolved_target == TARGET_DOCKER else None,
        enable_observability=observability,
        minimal=minimal,
        readonly=readonly,
        gateway=gateway,
        platform=platform,
        **({"startup_timeout": startup_timeout} if startup_timeout is not None else {}),
    )


def _execute_serve(
    config: str,
    replace_active_config: bool,
    image: str | None,
    router_image: str | None,
    envoy_image: str | None,
    dashboard_image: str | None,
    image_pull_policy: str,
    readonly: bool,
    minimal: bool,
    log_level: str | None,
    platform: str | None,
    algorithm: str | None,
    target: str | None,
    namespace: str | None,
    context: str | None,
    profile: str | None,
    chart_dir: str | None,
    runtime: str | None,
    recipe_env_names: tuple[str, ...] = (),
    startup_timeout: int | None = None,
    gateway: str | None = None,
    engine: bool = False,
    model_options: dict | None = None,
    observability: bool | None = None,
    observability_from_profile: bool = False,
    cli_workspace: bool = False,
    on_prepared: Callable[[Path], None] | None = None,
) -> Path | None:
    """Bootstrap workspace, resolve config, and delegate to the deployment backend.

    *minimal* leaves the Dashboard (and sr-bench) out; *observability*
    (default: not *minimal*) starts Jaeger, Prometheus and Grafana.
    *observability_from_profile*: the command line did not choose, so a
    Kubernetes Helm profile may.
    *cli_workspace*: *config* is Engine mode's own workspace, not the user's.
    *on_prepared* receives the local runtime config before the stack starts.
    Returns that runtime config on the docker target.
    """
    resolved_target = resolve_target(target)
    if observability is None:
        observability = not minimal
    # Without --minimal/--no-minimal/--observability, a Kubernetes profile
    # decides the observability stack; the CLI only overrides what it was told.
    deploy_observability = (
        None
        if observability_from_profile
        and observability
        and resolved_target == TARGET_KUBERNETES
        else observability
    )
    resolved_gateway = resolve_gateway(gateway)
    if startup_timeout is not None:
        validate_startup_timeout(startup_timeout)
    apply_container_runtime_override(runtime)
    backend = None
    if resolved_target == TARGET_KUBERNETES:
        config_path, source_setup_mode = _resolve_serve_config(
            config, resolved_target, announce=not cli_workspace
        )
        backend = _build_backend(
            resolved_target,
            namespace=namespace,
            context=context,
            profile=profile,
            chart_dir=chart_dir,
        )
    platform = resolve_execution_platform(
        platform,
        target=resolved_target,
        context=context,
        tolerations_provider=backend.router_tolerations if backend else None,
    )
    if engine and quiet_logs():
        artifact = (model_options or {}).get("artifact") or "the configured model"
        progress(f"Engine mode: serving {artifact} on the {platform} platform")
    available_devices = ()
    if model_options and any(
        key in model_options for key in ("data_parallel_size", "device_ids")
    ):
        if resolved_target != TARGET_DOCKER and "device_ids" in model_options:
            raise ValueError(
                "--device-ids selects Docker host GPUs; Kubernetes placements use allocation ordinals in --config"
            )
        available = placement_devices(platform, target=resolved_target, context=context)
        available_devices = (
            device_ordinals(available, platform, available)
            if resolved_target == TARGET_DOCKER
            else available
        )
        if "device_ids" in model_options:
            model_options = dict(model_options)
            model_options["device_ordinals"] = device_ordinals(
                model_options["device_ids"], platform, available
            )
            log.info(
                "GPU placement: host IDs %s -> runtime ordinals %s",
                model_options["device_ids"],
                model_options["device_ordinals"],
            )
    if resolved_target != TARGET_KUBERNETES:
        config_path, source_setup_mode = _resolve_serve_config(
            config, resolved_target, announce=not cli_workspace
        )
    log.info(f"Using config file: {config_path}")

    env_vars: dict[str, str] = (
        runtime_gpu_environment(platform) if resolved_target == TARGET_DOCKER else {}
    )
    if resolved_target == TARGET_DOCKER:
        # Kubernetes gets the mode from the Helm values' gateway.mode instead.
        apply_gateway_mode(env_vars, resolved_gateway)
    log_gateway_mode(resolved_gateway, resolved_target, explicit=gateway is not None)
    append_passthrough_env_vars(env_vars, config_path)
    recipe_env_bindings = configure_recipe_env_bindings(env_vars, recipe_env_names)
    runtime_lock = None
    try:
        effective_config_path, setup_mode, runtime_lock, effective_config_document = (
            _prepare_effective_serve_config(
                config_path,
                resolved_target=resolved_target,
                algorithm=algorithm,
                source_setup_mode=source_setup_mode,
                platform=platform,
                recipe_env_bindings=recipe_env_bindings,
                replace_active_config=replace_active_config,
                gateway=resolved_gateway,
                minimal=minimal,
                readonly=readonly,
                engine=engine,
                available_devices=available_devices,
                model_options=model_options,
                observability=observability,
                image=image,
                router_image=router_image,
                image_pull_policy=image_pull_policy,
            )
        )
        validate_setup_mode_flags(setup_mode, minimal, readonly)
        if on_prepared is not None and resolved_target == TARGET_DOCKER:
            on_prepared(Path(effective_config_path))
        apply_runtime_mode_env_vars(
            env_vars,
            minimal,
            readonly,
            setup_mode,
            platform,
            algorithm,
            log_level=log_level,
        )
        if resolved_target == TARGET_DOCKER:
            configure_runtime_override_env_vars(
                env_vars,
                config_path,
                effective_config_path,
            )
        _deploy_serve_backend(
            resolved_target=resolved_target,
            config_path=config_path,
            effective_config_path=effective_config_path,
            effective_config_document=effective_config_document,
            runtime_lock=runtime_lock,
            env_vars=env_vars,
            namespace=namespace,
            context=context,
            profile=profile,
            chart_dir=chart_dir,
            image=image,
            router_image=router_image,
            envoy_image=envoy_image,
            dashboard_image=dashboard_image,
            image_pull_policy=image_pull_policy,
            minimal=minimal,
            readonly=readonly,
            startup_timeout=startup_timeout,
            gateway=resolved_gateway,
            platform=_platform_hint(platform),
            observability=deploy_observability,
            backend=backend,
        )
    finally:
        if runtime_lock is not None:
            runtime_lock.close()
    return Path(effective_config_path) if resolved_target == TARGET_DOCKER else None


@click.command(cls=GroupedServeCommand, help=SERVE_HELP + MODE_HELP)
@click.argument("model", required=False)
@click.option(
    "--engine",
    "-e",
    is_flag=True,
    help="Start without recipe routing; otherwise start Router mode.",
)
@click.option(
    "--config",
    default="config.yaml",
    show_default=True,
    help="Path to the Router configuration.",
)
@click.option(
    "--recipe",
    "recipe_reference",
    default=None,
    metavar="ID|LINK",
    help=(
        "Start a routing recipe by its ID or recipes.vllm-sr.ai link before its "
        "models are connected; the Dashboard then sets them up. Takes --config's "
        "place; MODEL picks its decision model."
    ),
)
@click.option(
    "--replace-active-config",
    is_flag=True,
    help=(
        "Replace this local Docker stack's active runtime config from --config, "
        "discarding Dashboard edits."
    ),
)
@click.option(
    "--image",
    default=None,
    # The default tag follows the installed release, so the help names the
    # rule rather than the tag and the generated reference stays put.
    help=(
        "Docker image to use (default: "
        f"{VLLM_SR_CONTAINER_IMAGE_DEFAULT.rsplit(':', 1)[0]} at this release's "
        "tag, or latest from a source checkout)"
    ),
)
@click.option(
    "--router-image",
    default=None,
    help="Docker image for the router container (Docker target only; defaults to --image or VLLM_SR_IMAGE)",
)
@click.option(
    "--envoy-image",
    default=None,
    help="Docker image for the Envoy container (docker target with --gateway extproc; defaults to --image or VLLM_SR_IMAGE)",
)
@click.option(
    "--dashboard-image",
    default=None,
    help="Docker image for the dashboard container (Docker target only; defaults to --image or VLLM_SR_IMAGE)",
)
@click.option(
    "--image-pull-policy",
    type=click.Choice(
        [
            IMAGE_PULL_POLICY_ALWAYS,
            IMAGE_PULL_POLICY_IF_NOT_PRESENT,
            IMAGE_PULL_POLICY_NEVER,
        ],
        case_sensitive=False,
    ),
    default=DEFAULT_IMAGE_PULL_POLICY,
    help=f"Image pull policy: always, ifnotpresent, never (default: {DEFAULT_IMAGE_PULL_POLICY})",
)
@click.option(
    "--restart-policy",
    type=click.Choice(list(RESTART_POLICIES), case_sensitive=False),
    default=None,
    help=(
        "Restart policy of the containers this start creates: no (default), "
        "on-failure, unless-stopped, always. unless-stopped and always restart a "
        "crashed container and bring the stack back after a host reboot; "
        "vllm-sr stop still stops it."
    ),
)
@click.option(
    "--startup-timeout",
    type=click.IntRange(min=1),
    default=None,
    metavar="SECONDS",
    help=(
        "Startup readiness budget in seconds, including model loading and "
        f"compilation (default: {HEALTH_CHECK_TIMEOUT} for Docker, 3600 for Kubernetes)."
    ),
)
@click.option(
    "--readonly",
    is_flag=True,
    default=False,
    help="Run dashboard in read-only mode (disable config editing, allow playground only)",
)
@click.option(
    "--minimal/--no-minimal",
    default=None,
    help=(
        "Start without the Dashboard, sr-bench and the observability stack "
        "(Jaeger, Prometheus, Grafana). The default in engine mode; "
        "--no-minimal starts them all."
    ),
)
@click.option(
    "--dashboard",
    "with_dashboard",
    is_flag=True,
    default=False,
    help="Also start the Dashboard and sr-bench when minimal (engine mode's default).",
)
@click.option(
    "--observability",
    "with_observability",
    is_flag=True,
    default=False,
    help="Also start Jaeger, Prometheus and Grafana when minimal (engine mode's default).",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    default=False,
    help="Show every startup detail; engine mode otherwise prints a short summary.",
)
@click.option(
    "--log-level",
    type=click.Choice(
        ["debug", "info", "warn", "warning", "error", "dpanic", "panic", "fatal"],
        case_sensitive=False,
    ),
    default=None,
    help=(
        "Log level of the Router, or of the runtime in engine mode (debug, info, "
        "warn, error, dpanic, panic, fatal)"
    ),
)
@click.option(
    "--platform",
    type=click.Choice(PLATFORMS),
    default=None,
    help="Execution backend: auto (default) discovers the deployment target; cpu, cuda or rocm select it explicitly.",
)
@click.option(
    "--algorithm",
    type=click.Choice(ALGORITHM_OVERRIDE_TYPES, case_sensitive=False),
    default=None,
    help=(
        "Request-time base algorithm override for payload-safe algorithms: "
        f"{', '.join(ALGORITHM_OVERRIDE_TYPES)}. Algorithms that require an "
        "authored payload remain available in config.yaml. Cross-request learning "
        "uses global.router.learning.adaptation/protection."
    ),
)
@click.option("--target", default=None, help=TARGET_HELP)
@click.option(
    "--gateway",
    type=click.Choice(VALID_GATEWAYS, case_sensitive=False),
    default=None,
    help=GATEWAY_HELP,
)
@click.option(
    "--namespace", default=None, help="Kubernetes namespace (kubernetes target only)"
)
@click.option(
    "--context", default=None, help="kubectl / Helm context (kubernetes target only)"
)
@click.option(
    "--profile",
    default=None,
    help=(
        "Deployment profile: dev, prod (kubernetes target only). Selects "
        "values-<profile>.yaml defaults."
    ),
)
@click.option(
    "--chart-dir",
    default=None,
    help=(
        "Path to Helm chart directory (kubernetes target only; default: "
        "./deploy/helm/semantic-router, else the published chart for this version)"
    ),
)
@_container_runtime_options
@click.option(
    "--recipe-env",
    "recipe_env_names",
    multiple=True,
    metavar="NAME",
    help=(
        "Explicitly bind one host environment variable for the active Recipe. "
        "Repeat for multiple names; NAME=value is rejected."
    ),
)
@click.option(
    "--revision",
    default=None,
    help="Optional model branch, tag or commit; resolved once to an immutable startup revision.",
)
@click.option(
    "--data-parallel-size",
    "-dp",
    type=click.IntRange(min=1, max=64),
    default=None,
    help="Number of model replicas. Preserve configured placement; new GPU deployments use distinct available GPUs.",
)
@click.option(
    "--device-ids",
    default=None,
    metavar="IDS",
    help="Docker host GPU indices, e.g. 0 or 0,1. One index shares a GPU across replicas; otherwise use one per replica. Existing visibility masks are respected, not changed.",
)
@click.option(
    "--max-num-seqs",
    type=click.IntRange(min=1),
    default=None,
    help=(
        "Most rows one model forward holds, across requests: one per question of "
        "a decision request, one per input or window otherwise; 1 runs every row "
        "alone. Unset, the runtime picks it by the device (256 on GPUs with 160 GB "
        "or more, fewer on smaller ones, 8192 on the CPU)."
    ),
)
@click.option(
    "--max-num-batched-tokens",
    type=click.IntRange(min=8),
    default=None,
    help=(
        "Tokens one model forward may hold: the sum of its rows for models that "
        "pack merged rows, else its rows times its longest row. Unset, the runtime "
        "picks it by the device and a short startup calibration (at most 32768 on "
        "GPUs with 160 GB or more, 65536 on the CPU)."
    ),
)
@click.option(
    "--batch-window-ms",
    type=click.FloatRange(min=0, max=1000),
    default=None,
    help="How long the model runtime waits after the first request to collect more (runtime default 2.0).",
)
@click.option(
    "--dtype",
    type=click.Choice(["auto", "float32", "bfloat16", "float16"]),
    default=None,
    help="Precision the model computes in; auto (the runtime default) is the one it was published in.",
)
@click.option(
    "--enable-shared-context/--no-enable-shared-context",
    default=None,
    help=(
        "Compute the shared state of a multi-question decision request once "
        "(runtime default: on where the model family's records show no accuracy "
        "loss, Decision 2.0)."
    ),
)
@click.option(
    "--runtime-profile",
    hidden=True,
    expose_value=False,
    callback=removed_runtime_profile,
    is_eager=True,
)
@exit_with_logged_error(log, interrupt_message="\nInterrupted by user")
def serve(
    model: str | None,
    engine: bool,
    config: str,
    recipe_reference: str | None,
    replace_active_config: bool,
    image: str | None,
    router_image: str | None,
    envoy_image: str | None,
    dashboard_image: str | None,
    image_pull_policy: str,
    restart_policy: str | None,
    readonly: bool,
    minimal: bool | None,
    with_dashboard: bool,
    with_observability: bool,
    verbose: bool,
    log_level: str | None,
    platform: str | None,
    algorithm: str | None,
    target: str | None,
    gateway: str | None,
    namespace: str | None,
    context: str | None,
    profile: str | None,
    chart_dir: str | None,
    container_runtime: str | None,
    runtime: str | None,
    recipe_env_names: tuple[str, ...],
    startup_timeout: int | None,
    revision: str | None,
    data_parallel_size: int | None,
    device_ids: str | None,
    max_num_seqs: int | None,
    max_num_batched_tokens: int | None,
    batch_window_ms: float | None,
    dtype: str | None,
    enable_shared_context: bool | None,
) -> None:
    ctx = click.get_current_context()
    recipe = None
    if recipe_reference is not None:
        recipe_target = resolve_target(target)
        reject_recipe_options(ctx, engine, recipe_target, minimal, readonly)
        recipe, recipe_config = prepare_recipe(
            recipe_reference, platform=platform, decision_model=model
        )
        config, model = str(recipe_config), None
        platform = platform or recipe.platform or None
    model_options = validate_model_options(
        model=model,
        revision=revision,
        data_parallel_size=data_parallel_size,
        device_ids=device_ids,
        engine_args={
            "max_num_seqs": max_num_seqs,
            "max_num_batched_tokens": max_num_batched_tokens,
            "batch_window_ms": batch_window_ms,
            "dtype": dtype,
            "enable_shared_context": enable_shared_context,
        },
    )
    resolved_target = resolve_target(target)
    reject_misplaced_options(ctx, resolved_target)
    reject_envoy_options(ctx, resolve_gateway(gateway))
    if restart_policy is not None:
        # Every container builder of this start reads the policy from here.
        os.environ[RESTART_POLICY_ENV] = restart_policy.lower()
    if minimal is None:
        minimal = engine and resolved_target == TARGET_DOCKER
    workspace = (
        engine
        and resolved_target == TARGET_DOCKER
        and not explicit(ctx, "config")
        and not Path(config).exists()
    )
    if workspace:
        # Engine mode keeps a config of its own out of the working directory.
        config = str(engine_workspace_directory(model) / "config.yaml")
    quiet = engine and resolved_target == TARGET_DOCKER and not verbose
    set_quiet_logs(quiet)
    try:
        runtime_config = _execute_serve(
            config,
            replace_active_config,
            image,
            router_image,
            envoy_image,
            dashboard_image,
            image_pull_policy,
            readonly,
            minimal and not with_dashboard,
            log_level,
            platform,
            algorithm,
            resolved_target,
            namespace,
            context,
            profile,
            chart_dir,
            resolve_container_runtime(ctx, container_runtime, runtime),
            recipe_env_names,
            startup_timeout,
            gateway,
            engine=engine,
            model_options=model_options,
            observability=not minimal or with_observability,
            observability_from_profile=not (
                with_observability or explicit(ctx, "minimal")
            ),
            cli_workspace=workspace,
            on_prepared=recipe_marker_hook(recipe) if recipe else None,
        )
    finally:
        set_quiet_logs(False)
    if recipe is not None and runtime_config is not None:
        layout = resolve_runtime_stack()
        finish_recipe_serve(
            recipe,
            runtime_config,
            layout,
            dashboard_running=lambda: container_status(layout.dashboard_container_name)
            == "running",
        )


def reject_recipe_options(
    ctx: click.Context, engine: bool, target: str, minimal: bool | None, readonly: bool
) -> None:
    """--recipe starts Router mode with its own config, set up in the Dashboard."""
    if target == TARGET_KUBERNETES:
        raise click.UsageError(KUBERNETES_MESSAGE)
    if engine:
        raise click.UsageError("--recipe starts Router mode; remove --engine")
    if explicit(ctx, "config"):
        raise click.UsageError(
            "--recipe writes its own config; remove --config, or serve your file without --recipe"
        )
    if minimal or readonly:
        raise click.UsageError(
            "--recipe sets models up in the Dashboard; remove --minimal and --readonly"
        )


@click.command()
@click.argument(
    "service",
    type=click.Choice(["envoy", "router", "dashboard", "all"]),
    default="all",
)
@click.option("--target", default=None, help=TARGET_HELP)
@click.option(
    "--namespace", default=None, help="Kubernetes namespace (kubernetes target only)"
)
@click.option(
    "--context", default=None, help="kubectl / Helm context (kubernetes target only)"
)
@_container_runtime_options
@exit_with_logged_error(log)
def status(
    service: str,
    target: str | None,
    namespace: str | None,
    context: str | None,
    container_runtime: str | None,
    runtime: str | None,
) -> None:
    """
    Show status of vLLM Semantic Router services.

    Examples:
        vllm-sr status              # Show all services (Docker)
        vllm-sr status all          # Show all services
        vllm-sr status router       # Show router status
        vllm-sr status dashboard    # Show dashboard status
        vllm-sr status --target kubernetes  # Show Kubernetes status
    """
    apply_container_runtime_override(
        resolve_container_runtime(
            click.get_current_context(), container_runtime, runtime
        )
    )
    backend = _build_backend(target, namespace=namespace, context=context)
    backend.status(service)


@click.command()
@click.argument("service", type=click.Choice(["envoy", "router", "dashboard"]))
@click.option("--follow", "-f", is_flag=True, help="Follow log output")
@click.option("--target", default=None, help=TARGET_HELP)
@click.option(
    "--namespace", default=None, help="Kubernetes namespace (kubernetes target only)"
)
@click.option(
    "--context", default=None, help="kubectl / Helm context (kubernetes target only)"
)
@click.option(
    "--max-log-requests",
    type=click.IntRange(min=1),
    default=None,
    help=(
        "Maximum number of log streams to follow at once; kubectl allows 5 "
        "by default (kubernetes target only)"
    ),
)
@_container_runtime_options
@exit_with_logged_error(log, interrupt_message="\nLog streaming stopped")
def logs(
    service: str,
    follow: bool,
    target: str | None,
    namespace: str | None,
    context: str | None,
    max_log_requests: int | None,
    container_runtime: str | None,
    runtime: str | None,
) -> None:
    """
    Show logs from vLLM Semantic Router service.

    Examples:
        vllm-sr logs envoy
        vllm-sr logs router
        vllm-sr logs dashboard
        vllm-sr logs envoy --follow
        vllm-sr logs router -f
        vllm-sr logs router --target kubernetes     # Kubernetes logs
        vllm-sr logs router --target kubernetes -f  # Follow K8s logs
        vllm-sr logs router --target kubernetes -f --max-log-requests 10  # More than five Pods
    """
    apply_container_runtime_override(
        resolve_container_runtime(
            click.get_current_context(), container_runtime, runtime
        )
    )
    backend = _build_backend(target, namespace=namespace, context=context)
    backend.logs(service, follow=follow, max_log_requests=max_log_requests)


@click.command()
@click.option("--target", default=None, help=TARGET_HELP)
@click.option(
    "--namespace", default=None, help="Kubernetes namespace (kubernetes target only)"
)
@click.option(
    "--context", default=None, help="kubectl / Helm context (kubernetes target only)"
)
@_container_runtime_options
@exit_with_logged_error(log)
def stop(
    target: str | None,
    namespace: str | None,
    context: str | None,
    container_runtime: str | None,
    runtime: str | None,
) -> None:
    """
    Stop vLLM Semantic Router.

    Examples:
        vllm-sr stop                # Stop Docker stack
        vllm-sr stop --target kubernetes  # Uninstall Helm release
    """
    apply_container_runtime_override(
        resolve_container_runtime(
            click.get_current_context(), container_runtime, runtime
        )
    )
    backend = _build_backend(target, namespace=namespace, context=context)
    backend.teardown()


@click.command()
@click.option("--no-open", is_flag=True, help="Don't open browser, just show URL")
@click.option("--target", default=None, help=TARGET_HELP)
@click.option(
    "--namespace", default=None, help="Kubernetes namespace (kubernetes target only)"
)
@click.option(
    "--context", default=None, help="kubectl / Helm context (kubernetes target only)"
)
@_container_runtime_options
@exit_with_logged_error(log)
def dashboard(
    no_open: bool,
    target: str | None,
    namespace: str | None,
    context: str | None,
    container_runtime: str | None,
    runtime: str | None,
) -> None:
    """
    Open the dashboard in your default web browser.

    Examples:
        vllm-sr dashboard                   # Docker dashboard
        vllm-sr dashboard --target kubernetes  # Show K8s address and port forward
        vllm-sr dashboard --no-open
    """
    apply_container_runtime_override(
        resolve_container_runtime(
            click.get_current_context(), container_runtime, runtime
        )
    )
    resolved_target = resolve_target(target)
    backend = _build_backend(resolved_target, namespace=namespace, context=context)
    if not backend.is_running():
        raise ValueError("vLLM Semantic Router is not running")

    dashboard_url = backend.get_dashboard_url()
    if dashboard_url is None:
        raise ValueError("Dashboard URL could not be determined")

    if resolved_target == TARGET_KUBERNETES:
        # The Kubernetes address is a ClusterIP, reachable from inside the
        # cluster only, so a browser on this machine cannot open it.
        heading("Dashboard")
        fields((("In cluster", dashboard_url),))
        port_forward = backend.get_dashboard_port_forward()
        if port_forward is not None:
            heading("Local access")
            echo(f"  {port_forward}")
        return

    if no_open:
        heading("Dashboard")
        fields((("URL", dashboard_url),))
        return

    if not webbrowser.open(dashboard_url):
        raise ValueError(
            f"Could not open a browser. Open {dashboard_url} manually or use --no-open."
        )
    success("Dashboard opened in your browser")
    fields((("URL", dashboard_url),))

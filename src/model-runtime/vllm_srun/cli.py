"""``vllm-srun`` command line; ``vllm-sr serve <model>`` delegates to ``serve`` here."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import fields

from .accel.autotune import AUTOTUNE_ENV
from .config import (
    DEFAULT_MAX_NUM_BATCHED_TOKENS,
    DEFAULT_MAX_NUM_SEQS,
    DTYPES,
    TENSOR_PARALLEL_SIZES,
    EngineArgs,
    ModelConfig,
    OptionError,
    ServeConfig,
    load_models_file,
    spin_count,
    split_revision,
)
from .plugins import registry
from .registry import builtin
from .registry.artifacts import DIGEST_ENV

if sys.platform != "win32":
    import pwd

log = logging.getLogger("vllm_srun")
SERVE_DEFAULTS = ServeConfig()
ENGINE_DEFAULTS = EngineArgs()
MODEL_DEFAULTS = {field.name: field.default for field in fields(ModelConfig)}
# Flags that were removed, and what replaced them.
REMOVED_FLAGS = {
    "--profile": (
        "batching is on by default; set --max-num-seqs, --max-num-batched-tokens, "
        "--batch-window-ms, --enable-shared-context or --dtype instead"
    ),
    "--max-batch-tokens": "it is --max-num-batched-tokens",
}
# ServeConfig fields set by a flag that is not the field's name with dashes.
SERVE_FLAGS = {"memory_budget_gib": "--memory-budget"}


class RemovedFlag(argparse.Action):
    """A removed flag: refuse it and name what replaced it."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        flag = option_string or self.dest
        parser.error(f"{flag} was removed; {REMOVED_FLAGS[flag]}")


def add_serve_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model",
        nargs="*",
        help=(
            "Hub repository ID, built-in model name, or local package directory; "
            "several models share one process, and MODEL@REVISION pins a revision"
        ),
    )
    parser.add_argument(
        "--models",
        dest="models_file",
        help="YAML file listing the models to serve with their own name, revision, device and engine arguments",
    )
    parser.add_argument(
        "--revision",
        help="40-hex commit; required for a Hub model that is not built in (one MODEL only)",
    )
    parser.add_argument(
        "--device",
        default=MODEL_DEFAULTS["device"],
        help="auto, or an installed accelerator with an optional :N: cpu, cuda, npu, rocm, xpu and mps are built in (default: %(default)s)",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        choices=TENSOR_PARALLEL_SIZES,
        help=(
            "devices per replica (default: 1). For native MOBIUS-1 text, list "
            "two CUDA GPUs or two or four NPUs in rank order, e.g. --device cuda:0,1 "
            "--tensor-parallel-size 2. With multiple models, set tensor_parallel_size "
            "per entry in --models"
        ),
    )
    parser.add_argument(
        "--host",
        default=SERVE_DEFAULTS.host,
        help="TCP bind address (default: %(default)s)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=SERVE_DEFAULTS.port,
        help="TCP port (default: %(default)s)",
    )
    parser.add_argument("--uds", help="serve on this Unix domain socket instead of TCP")
    for flag in REMOVED_FLAGS:
        parser.add_argument(flag, nargs="?", action=RemovedFlag, help=argparse.SUPPRESS)
    parser.add_argument(
        "--engine",
        default=MODEL_DEFAULTS["engine"],
        help="engine plugin, or auto: the first that runs the model, native first (default: %(default)s)",
    )
    parser.add_argument(
        "--family", help="model family plugin (default: detected from the package)"
    )
    parser.add_argument(
        "--served-model-name",
        help="model ID reported by the API (default: the package name)",
    )
    parser.add_argument("--threads", type=int, help="CPU threads for the model")
    parser.add_argument(
        "--memory-budget",
        type=float,
        help="refuse to load a model estimated above this many GiB",
    )
    parser.add_argument(
        "--max-queue",
        type=int,
        default=SERVE_DEFAULTS.max_queue,
        help="queued requests before 429 (default: %(default)s)",
    )
    parser.add_argument(
        "--max-queued-tokens",
        type=int,
        default=SERVE_DEFAULTS.max_queued_tokens,
        help="queued tokens before 429 (default: %(default)s)",
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=ENGINE_DEFAULTS.max_num_seqs,
        help=(
            "most rows one forward holds, across requests: one per question of a "
            "decision request, one per input or window otherwise; 1 runs every row "
            "alone (default: by the device's class, 256 on GPUs with 160 GB or more "
            "and fewer on smaller ones, adjusted by a short startup calibration; "
            f"{DEFAULT_MAX_NUM_SEQS} on the CPU)"
        ),
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=ENGINE_DEFAULTS.max_num_batched_tokens,
        help=(
            "tokens one forward may hold: the sum of its rows, each rounded up to 8, "
            "for models that pack merged rows into one sequence, else its rows times "
            "its longest row (default: by the device's class, 32768 on GPUs with "
            "160 GB or more and less on smaller ones, adjusted by a short startup "
            f"calibration; {DEFAULT_MAX_NUM_BATCHED_TOKENS} on the CPU)"
        ),
    )
    parser.add_argument(
        "--batch-window-ms",
        type=float,
        default=ENGINE_DEFAULTS.batch_window_ms,
        help=(
            "how long the scheduler waits after the first request to collect more, "
            "when --max-num-seqs is above 1 (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--dtype",
        choices=DTYPES,
        default=ENGINE_DEFAULTS.dtype,
        help=(
            "precision the backbone computes in; auto is the precision the model "
            "was published in (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--enable-shared-context",
        action=argparse.BooleanOptionalAction,
        default=ENGINE_DEFAULTS.enable_shared_context,
        help=(
            "compute the shared state of a multi-question decision request once "
            "(default: on where the model family's records show no accuracy loss, "
            "Decision 2.0; off for the others)"
        ),
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=ENGINE_DEFAULTS.max_model_len,
        help=(
            "most input tokens one decision question may have, at most the model "
            "package's limit; a longer question fails with max_length_exceeded "
            "before any forward (default: the package's limit)"
        ),
    )
    parser.add_argument(
        "--layer-yield-tokens",
        type=int,
        default=ENGINE_DEFAULTS.layer_yield_tokens,
        help=(
            "a batch of more tokens than this pauses between its backbone layers, so "
            "waiting batches of at most this many tokens whose requests are expected "
            "to finish first run before it continues; set it above the size of the "
            "requests that should go first; models whose backbone cannot pause run "
            "as before; 0 never pauses (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--batch-invariant",
        action=argparse.BooleanOptionalAction,
        default=ENGINE_DEFAULTS.batch_invariant,
        help=(
            "answer every row the same alone or in any batch: invariant kernel "
            "variants where the device has them, else each row alone; needs "
            "--dtype auto and no shared context (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--media-workers",
        type=int,
        default=SERVE_DEFAULTS.media_workers,
        help=(
            "worker processes that decode and resize request images and videos; "
            "0 decodes them in the request threads (default: one per 16 CPUs the "
            "process may use, at most 4, when a served model reads media)"
        ),
    )
    parser.add_argument(
        "--max-request-bytes",
        type=int,
        default=SERVE_DEFAULTS.max_request_bytes,
        help="largest accepted request body in bytes (default: %(default)s)",
    )
    parser.add_argument(
        "--systemone-schema",
        choices=("vllm-sr/5.0", "vllm-sr/4.0"),
        default=SERVE_DEFAULTS.systemone_schema,
        help=(
            "the System One schema /v1/systemone and /v1/systemone/batch speak: vllm-sr/5.0, or vllm-sr/4.0, "
            "which also accepts the earlier contract's request forms (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--max-bundle-tasks",
        type=int,
        default=SERVE_DEFAULTS.max_bundle_tasks,
        help="most tasks one /v1/bundle request may carry (default: %(default)s)",
    )
    parser.add_argument(
        "--load-attempts",
        type=int,
        default=SERVE_DEFAULTS.load_attempts,
        help="loads of a model before it stays failed; package and golden failures, a wrong --device name, an index its accelerator does not have, CUDA that is not available and a --max-model-len above the package's limit are never retried (default: %(default)s)",
    )
    parser.add_argument(
        "--load-retry-seconds",
        type=float,
        default=SERVE_DEFAULTS.load_retry_seconds,
        help="wait before the first reload of a model that failed to load, doubling up to 300 s (default: %(default)s)",
    )
    parser.add_argument(
        "--forward-timeout-seconds",
        type=float,
        default=SERVE_DEFAULTS.forward_timeout_seconds,
        help=(
            "a forward running longer makes GET /health/live and GET /health answer 503 "
            "until it returns, so a liveness probe restarts a hung worker; 0 turns this "
            "watchdog off (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--shutdown-grace-seconds",
        type=float,
        default=SERVE_DEFAULTS.shutdown_grace_seconds,
        help=(
            "on SIGTERM, how long the server waits for requests and forwards in flight; "
            "it then exits even while a forward runs, logging what it abandoned "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--result-cache-entries",
        type=int,
        default=SERVE_DEFAULTS.result_cache_entries,
        help=(
            "item results each model keeps by content hash, for families that allow it; "
            "0 disables (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--cache-dir", help="Hugging Face cache directory (default: HF_HUB_CACHE)"
    )
    parser.add_argument("--offline", action="store_true", help="use only cached files")
    parser.add_argument(
        "--base-path", help="local copy of an adapter package's pinned base"
    )
    parser.add_argument(
        "--accept-licence",
        action="append",
        default=[],
        help="accept a restricted licence identifier",
    )
    parser.add_argument(
        "--log-level",
        default=SERVE_DEFAULTS.log_level,
        choices=("debug", "info", "warning", "error"),
    )
    parser.add_argument(
        "--autotune-cache",
        default=os.environ.get(AUTOTUNE_ENV),
        help=(
            "record and reuse GPU kernel autotuning and compiled kernels in this "
            "directory; processes that share a warm cache answer alike, and built-in "
            "models pin their kernel choices on gfx942 (MI300X, MI325X) "
            f"(default: ${AUTOTUNE_ENV})"
        ),
    )
    parser.add_argument(
        "--digest-cache",
        default=os.environ.get(DIGEST_ENV),
        help=(
            "reuse a package file's SHA-256 recorded in this directory while the file's "
            "device, inode, size, mtime and ctime are unchanged "
            f"(default: ${DIGEST_ENV}; unset hashes every file at every start)"
        ),
    )


def _engine_args(args: argparse.Namespace) -> EngineArgs:
    try:
        return EngineArgs(
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            batch_window_ms=args.batch_window_ms,
            dtype=args.dtype,
            enable_shared_context=args.enable_shared_context,
            max_model_len=args.max_model_len,
            layer_yield_tokens=args.layer_yield_tokens,
            batch_invariant=args.batch_invariant,
        )
    except ValueError as exc:
        raise SystemExit(f"--{str(exc).replace('_', '-')}") from exc


def _models(
    args: argparse.Namespace, engine_args: EngineArgs
) -> tuple[ModelConfig, ...]:
    """The served models, from MODEL arguments or --models."""
    positional = list(args.model or [])
    placement = {"device": args.device, "engine": args.engine, "family": args.family}
    if args.tensor_parallel_size is not None:
        if len(positional) > 1:
            raise SystemExit("--tensor-parallel-size applies to one model")
        placement["tensor_parallel_size"] = args.tensor_parallel_size
    if args.models_file:
        if positional:
            raise SystemExit("give either MODEL arguments or --models, not both")
        if args.revision or args.served_model_name:
            raise SystemExit(
                "--revision and --served-model-name apply to one MODEL argument"
            )
        try:
            return load_models_file(args.models_file, engine_args, placement)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    if not positional:
        raise SystemExit("serve needs a MODEL argument or --models FILE")
    if len(positional) > 1 and (args.revision or args.served_model_name):
        raise SystemExit(
            "--revision and --served-model-name apply to one MODEL argument"
        )
    models = []
    for value in positional:
        model, revision = split_revision(value)
        if revision and args.revision and revision != args.revision:
            raise SystemExit(f"{value} conflicts with --revision {args.revision}")
        models.append(
            ModelConfig(
                model=model,
                revision=revision or args.revision,
                name=args.served_model_name,
                memory_budget_gib=args.memory_budget,
                **placement,
            )
        )
    return tuple(models)


def config_from_args(args: argparse.Namespace) -> ServeConfig:
    engine_args = _engine_args(args)
    models = _models(args, engine_args)
    try:
        if any(model.tensor_parallel_size != 1 for model in models):
            from .placement import tp_targets

            tp_targets(models)
        return ServeConfig(
            models=models,
            host=args.host,
            port=args.port,
            uds=args.uds,
            max_bundle_tasks=args.max_bundle_tasks,
            load_attempts=args.load_attempts,
            load_retry_seconds=args.load_retry_seconds,
            result_cache_entries=args.result_cache_entries,
            threads=args.threads,
            memory_budget_gib=args.memory_budget,
            max_queue=args.max_queue,
            max_queued_tokens=args.max_queued_tokens,
            engine_args=engine_args,
            max_request_bytes=args.max_request_bytes,
            systemone_schema=args.systemone_schema,
            cache_dir=args.cache_dir,
            offline=args.offline,
            base_path=args.base_path,
            accept_licences=tuple(args.accept_licence),
            log_level=args.log_level,
            autotune_cache=args.autotune_cache,
            digest_cache=args.digest_cache,
            media_workers=args.media_workers,
            forward_timeout_seconds=args.forward_timeout_seconds,
            shutdown_grace_seconds=args.shutdown_grace_seconds,
        )
    except OptionError as exc:
        # ServeConfig names the field it refuses; the operator set a flag.
        flag = SERVE_FLAGS.get(exc.field, f"--{exc.field.replace('_', '-')}")
        raise SystemExit(f"{flag} {exc.requirement}") from exc
    except ValueError as exc:
        if all(model.tensor_parallel_size == 1 for model in models):
            raise
        raise SystemExit(str(exc)) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vllm-srun", description="vLLM Semantic Router model runtime"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser(
        "serve", help="serve one or more models over HTTP (TCP or a Unix socket)"
    )
    add_serve_arguments(serve)
    commands.add_parser(
        "models", help="list the built-in models and their pinned revisions"
    )
    commands.add_parser(
        "plugins",
        help="list the installed families, engines and accelerators",
    )
    commands.add_parser(
        "devices",
        help="list, as JSON, the devices of this host and the one --device auto takes",
    )
    fixture = commands.add_parser(
        "fixture",
        help="write a tiny random-weight package of a family (tests, E2E)",
    )
    fixture.add_argument("output", help="directory to create")
    fixture.add_argument(
        "--family",
        default="decision2",
        help="family whose package format to write (default: decision2)",
    )
    fixture.add_argument(
        "--variant",
        help="family-specific variant, for example a backbone or a head kind",
    )
    fixture.add_argument("--seed", type=int, default=0)
    return parser


def default_identity() -> None:
    """Defaults for a uid with no passwd entry (OpenShift, the router images).

    PyTorch's compile caches name the user (``getpass.getuser``) and live under
    ``HOME``; without a passwd entry, ``USER`` or a writable ``HOME`` the first
    model load fails. Set variables are kept. Windows has no passwd database;
    ``getpass.getuser`` reads ``USERNAME`` there, so nothing is set.
    """
    if sys.platform == "win32":
        return
    try:
        pwd.getpwuid(os.getuid())
        return
    except KeyError:
        pass
    scratch = tempfile.gettempdir()
    os.environ.setdefault("USER", "vllm-srun")
    home = os.environ.get("HOME")
    if not home or not os.access(home, os.W_OK):
        os.environ["HOME"] = scratch
    os.environ.setdefault(
        "TORCHINDUCTOR_CACHE_DIR", os.path.join(scratch, "torchinductor")
    )


def choose_spin_count(config: ServeConfig) -> None:
    """Set libgomp's spin count for the models this process serves (``spin_count``); a set value is kept.

    libgomp reads it once, when PyTorch loads.
    """
    value = spin_count(config.served_models())
    if value is None or "GOMP_SPINCOUNT" in os.environ:
        return
    if "torch" in sys.modules:
        log.warning(
            "PyTorch is already loaded, so GOMP_SPINCOUNT=%s takes effect only in a new process",
            value,
        )
    os.environ["GOMP_SPINCOUNT"] = value


ALLOCATOR_SETTINGS = (
    "PYTORCH_ALLOC_CONF",
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_HIP_ALLOC_CONF",
)


def expand_cuda_segments() -> None:
    """Let PyTorch's CUDA allocator grow its segments; an operator's allocator settings are kept.

    With fixed segments a long Decision 3.0 forward kept about as much memory
    reserved but unused as its activations took (#7179). PyTorch reads the
    setting when CUDA initializes, so it is set after ``choose_spin_count``
    and before the server touches the device. ROCm is left as it is: its
    allocator reads the same variable and was not measured.
    """
    if any(name in os.environ for name in ALLOCATOR_SETTINGS):
        return
    import torch

    if torch.version.cuda is None or torch.version.hip is not None:
        return
    if torch.cuda.is_initialized():
        log.warning(
            "CUDA is already initialized, so expandable_segments takes effect only in a new process"
        )
        return
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def main(argv: Sequence[str] | None = None) -> int:
    default_identity()
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        logging.basicConfig(
            level=args.log_level.upper(),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        config = config_from_args(args)
        choose_spin_count(config)
        expand_cuda_segments()
        from .api.server import serve

        serve(config)
        return 0
    if args.command == "models":
        for model in builtin.all_models():
            print(
                f"{model.repo_id}@{model.revision}  {model.backbone}  {model.loaded_parameters:,} parameters"
            )
        return 0
    if args.command == "plugins":
        print(
            json.dumps(
                {
                    kind: sorted(entries)
                    for kind, entries in registry.discover().items()
                },
                indent=2,
            )
        )
        return 0
    if args.command == "devices":
        from .devices import report

        print(json.dumps(report(), indent=2))
        return 0
    if args.command == "fixture":
        from .testing.fixtures import write_fixture

        print(
            write_fixture(
                args.output, family=args.family, variant=args.variant, seed=args.seed
            )
        )
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())

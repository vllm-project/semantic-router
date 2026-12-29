import os
import sys

import pytest
from vllm_srun import cli
from vllm_srun.cli import build_parser, config_from_args, main
from vllm_srun.config import (
    EngineArgs,
    ModelConfig,
    OptionError,
    ServeConfig,
    load_models_file,
)
from vllm_srun.plugins import registry


def test_serve_arguments_map_to_the_config():
    args = build_parser().parse_args(
        [
            "serve",
            "vllm-sr/Decision-2.0-Kai-0.6B",
            "--revision",
            "cd49ea38",
            "--device",
            "rocm:1",
            "--uds",
            "/tmp/x.sock",
            "--max-num-seqs",
            "8",
            "--max-num-batched-tokens",
            "4096",
            "--batch-window-ms",
            "0.5",
            "--dtype",
            "bfloat16",
            "--no-enable-shared-context",
            "--max-model-len",
            "32000",
            "--accept-licence",
            "cc-by-4.0",
        ]
    )
    config = config_from_args(args)
    (model,) = config.models
    assert (model.model, model.revision) == (
        "vllm-sr/Decision-2.0-Kai-0.6B",
        "cd49ea38",
    )
    assert model.device == "rocm:1"
    assert config.uds == "/tmp/x.sock" and config.host == "127.0.0.1"
    assert config.accept_licences == ("cc-by-4.0",)
    expected = EngineArgs(
        max_num_seqs=8,
        max_num_batched_tokens=4096,
        batch_window_ms=0.5,
        dtype="bfloat16",
        enable_shared_context=False,
        max_model_len=32000,
    )
    assert config.engine_args == expected
    assert model.engine_args(config.engine_args) == expected


def test_engine_arguments_default_to_merging_requests():
    config = config_from_args(build_parser().parse_args(["serve", "m"]))
    # The batch limits are left to the runtime, which picks them by the device.
    assert config.engine_args == EngineArgs(
        max_num_seqs=None,
        max_num_batched_tokens=None,
        batch_window_ms=2.0,
        dtype="auto",
        enable_shared_context=None,
        max_model_len=None,
    )
    assert config.media_workers is None
    assert (
        config_from_args(
            build_parser().parse_args(["serve", "m", "--media-workers", "0"])
        ).media_workers
        == 0
    )
    assert config_from_args(
        build_parser().parse_args(["serve", "m", "--enable-shared-context"])
    ).engine_args.enable_shared_context


@pytest.mark.parametrize(
    "argv, message",
    [
        (
            ["--profile", "exact"],
            "--profile was removed; batching is on by default; set --max-num-seqs, "
            "--max-num-batched-tokens, --batch-window-ms, --enable-shared-context or "
            "--dtype instead",
        ),
        (["--profile"], "--profile was removed"),
        (
            ["--max-batch-tokens", "1024"],
            "--max-batch-tokens was removed; it is --max-num-batched-tokens",
        ),
    ],
)
def test_removed_flags_name_their_replacements(capsys, argv, message):
    with pytest.raises(SystemExit) as exit_:
        build_parser().parse_args(["serve", "m", *argv])
    assert exit_.value.code == 2 and message in capsys.readouterr().err


def test_merge_lora_names_adapter_networks():
    argv = ["serve", "m", "--merge-lora", "router,span"]
    config = config_from_args(build_parser().parse_args(argv))
    assert config.engine_args.merge_lora == ("router", "span")
    assert EngineArgs(merge_lora=["router"]).describe(False)["merge_lora"] == ["router"]
    with pytest.raises(ValueError, match="merge_lora must be a list of adapter names"):
        EngineArgs(merge_lora="router")


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--max-num-seqs", "0"], "--max-num-seqs must be at least 1"),
        (
            ["--max-num-batched-tokens", "4"],
            "--max-num-batched-tokens must be at least 8",
        ),
        (["--batch-window-ms", "-1"], "--batch-window-ms must be between 0 and 1000"),
        (["--layer-yield-tokens", "-1"], "--layer-yield-tokens must be at least 0"),
        (["--max-model-len", "0"], "--max-model-len must be at least 1"),
        (
            ["--batch-invariant", "--enable-shared-context"],
            "--batch-invariant runs without enable-shared-context",
        ),
        (
            ["--batch-invariant", "--dtype", "float32"],
            "--batch-invariant runs at dtype auto only",
        ),
        (
            ["--merge-lora", "router", "--dtype", "bfloat16"],
            "--merge-lora runs at dtype auto or float32 only",
        ),
    ],
)
def test_invalid_engine_arguments_are_refused(argv, message):
    with pytest.raises(SystemExit, match=message):
        config_from_args(build_parser().parse_args(["serve", "m", *argv]))


# A process option's flag, its ServeConfig field, values out of its range and
# what the refusal asks for.
OUT_OF_RANGE = [
    ("--max-request-bytes", "max_request_bytes", ("0", "-1"), "a positive integer"),
    ("--max-bundle-tasks", "max_bundle_tasks", ("0", "-1"), "a positive integer"),
    ("--threads", "threads", ("0", "-2"), "a positive integer"),
    ("--max-queue", "max_queue", ("-1",), "a non-negative integer"),
    ("--max-queued-tokens", "max_queued_tokens", ("-1",), "a non-negative integer"),
    (
        "--result-cache-entries",
        "result_cache_entries",
        ("-1",),
        "a non-negative integer",
    ),
    ("--media-workers", "media_workers", ("-1",), "a non-negative integer"),
    (
        "--memory-budget",
        "memory_budget_gib",
        ("0", "-1", "nan", "inf"),
        "a positive number of GiB",
    ),
    (
        "--load-retry-seconds",
        "load_retry_seconds",
        ("-1", "nan", "inf"),
        "a non-negative number of seconds",
    ),
]


@pytest.mark.parametrize(
    "flag, field, value, requirement",
    [
        (flag, field, value, requirement)
        for flag, field, values, requirement in OUT_OF_RANGE
        for value in values
    ],
)
def test_out_of_range_serve_options_are_refused(flag, field, value, requirement):
    args = build_parser().parse_args(["serve", "m", flag, value])
    with pytest.raises(SystemExit, match=f"^{flag} must be {requirement}$"):
        config_from_args(args)
    parsed = getattr(args, flag[2:].replace("-", "_"))
    with pytest.raises(
        OptionError, match=f"^{field} must be {requirement}$"
    ) as refusal:
        ServeConfig(**{field: parsed})
    assert refusal.value.field == field


def test_a_refusal_that_names_no_option_keeps_its_message():
    args = build_parser().parse_args(["serve", "m"])
    # The parser refuses this value itself; set it past the parser.
    args.systemone_schema = "vllm-sr/3.0"
    with pytest.raises(
        ValueError, match=r"^systemone_schema is vllm-sr/5\.0"
    ) as refusal:
        config_from_args(args)
    assert not isinstance(refusal.value, OptionError)


@pytest.mark.parametrize(
    "field, value",
    [
        ("max_request_bytes", 1.5),
        ("max_bundle_tasks", "64"),
        ("threads", True),
        ("max_queue", 2.0),
        ("memory_budget_gib", "8"),
        ("memory_budget_gib", True),
        ("load_retry_seconds", "5"),
    ],
)
def test_serve_options_of_the_wrong_type_are_refused(field, value):
    with pytest.raises(ValueError, match=f"^{field} must be "):
        ServeConfig(**{field: value})


def test_serve_options_keep_zero_where_it_is_a_setting():
    config = config_from_args(
        build_parser().parse_args(
            [
                "serve",
                "m",
                *("--max-queue", "0"),
                *("--max-queued-tokens", "0"),
                *("--result-cache-entries", "0"),
                *("--load-retry-seconds", "0"),
            ]
        )
    )
    assert (config.max_queue, config.max_queued_tokens) == (0, 0)
    assert (config.result_cache_entries, config.load_retry_seconds) == (0, 0.0)
    # Left out, the runtime picks the threads and no budget applies.
    assert config.threads is None and config.memory_budget_gib is None


def test_models_and_fixture_commands(capsys, tmp_path):
    assert main(["models"]) == 0
    out = capsys.readouterr().out
    assert (
        "vllm-sr/Decision-2.0-Vega-27B@7aec49ae11a18741706da549ab626b9052795fe7" in out
    )
    assert main(["fixture", str(tmp_path / "pkg"), "--variant", "qwen3"]) == 0
    assert (tmp_path / "pkg" / "MODEL_MANIFEST.json").is_file()
    assert (
        main(
            [
                "fixture",
                str(tmp_path / "hybrid"),
                "--family",
                "decision2",
                "--variant",
                "qwen3_5",
            ]
        )
        == 0
    )
    assert (tmp_path / "hybrid" / "MODEL_MANIFEST.json").is_file()
    for family in ("nobody", "fixtures", "omni"):
        with pytest.raises(ValueError, match="no fixture writer"):
            main(["fixture", str(tmp_path / family), "--family", family])


BUILTIN_FAMILIES = (
    "decision1",
    "decision2",
    "multimodal_embedding",
    "task_heads",
    "vela2",
)


@pytest.mark.parametrize("family", BUILTIN_FAMILIES)
def test_every_built_in_family_writes_fixtures_it_detects(family, tmp_path):
    import importlib

    from vllm_srun.plugins.base import PackageRef

    assert set(BUILTIN_FAMILIES) <= set(registry.names("families"))
    module = importlib.import_module(f"vllm_srun.testing.{family}")
    loaded = registry.plugin("families", family).load()()
    for variant in module.VARIANTS:
        output = tmp_path / variant
        args = ["fixture", str(output), "--family", family, "--variant", variant]
        assert main(args) == 0
        assert loaded.detect(PackageRef(output)), variant


def test_several_models_share_the_process_options(tmp_path):
    args = build_parser().parse_args(
        [
            "serve",
            "vllm-sr/Decision-2.0-Kai-0.6B@cd49ea38",
            str(tmp_path),
            "--device",
            "cpu",
        ]
    )
    config = config_from_args(args)
    assert len(config.models) == 2
    kai, local = config.models
    assert (kai.model, kai.revision, kai.device) == (
        "vllm-sr/Decision-2.0-Kai-0.6B",
        "cd49ea38",
        "cpu",
    )
    assert (local.model, local.revision) == (str(tmp_path), None)
    (single,) = config_from_args(
        build_parser().parse_args(["serve", "acme/model@" + "a" * 40])
    ).models
    assert single.model == "acme/model" and single.revision == "a" * 40


def test_a_models_file_lists_each_model(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(
        "models:\n"
        "  - {model: vllm-sr/Decision-2.0-Kai-0.6B, name: kai, device: cpu}\n"
        "  - {model: /models/pii, name: pii, max_num_seqs: 1, dtype: float32,"
        " options: {head: default}}\n"
    )
    config = config_from_args(
        build_parser().parse_args(
            ["serve", "--models", str(path), "--batch-window-ms", "1"]
        )
    )
    assert [model.name for model in config.models] == ["kai", "pii"]
    assert config.models[1].options == {"head": "default"}
    assert config.served_models() == config.models
    kai, pii = (model.engine_args(config.engine_args) for model in config.models)
    assert (kai.max_num_seqs, kai.batch_window_ms, kai.dtype) == (None, 1.0, "auto")
    assert (pii.max_num_seqs, pii.batch_window_ms, pii.dtype) == (1, 1.0, "float32")


def test_models_file_entries_take_the_placement_flags_they_leave_out(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(
        "models:\n"
        "  - {model: /models/bare, name: bare}\n"
        "  - {model: /models/own, name: own, device: cpu, engine: native,"
        " family: decision2}\n"
        "  - {model: /models/half, name: half, engine: native}\n"
        "  - {model: /models/null, name: null-fields, device: null, engine: null,"
        " family: null}\n"
    )
    argv = ["serve", "--models", str(path), "--device", "cuda:0"]
    argv += ["--engine", "onnxruntime", "--family", "task_heads"]
    bare, own, half, null = config_from_args(build_parser().parse_args(argv)).models
    placement = lambda model: (model.device, model.engine, model.family)  # noqa: E731
    assert placement(bare) == ("cuda:0", "onnxruntime", "task_heads")
    assert placement(own) == ("cpu", "native", "decision2")
    assert placement(half) == ("cuda:0", "native", "task_heads")
    assert placement(null) == placement(bare)


def test_models_file_without_placement_flags_keeps_the_model_defaults(tmp_path):
    """The flags' defaults are the model's, so passing them through changes nothing."""
    path = tmp_path / "models.yaml"
    path.write_text(
        "models:\n  - {model: /models/bare}\n"
        "  - {model: /models/null, device: null, engine: null}\n"
    )
    args = build_parser().parse_args(["serve", "--models", str(path)])
    bare, null = config_from_args(args).models
    assert (null.device, null.engine) == (bare.device, bare.engine)
    default = ModelConfig(model="/models/bare")
    assert (bare.device, bare.engine, bare.family) == (
        default.device,
        default.engine,
        default.family,
    )
    assert (args.device, args.engine, args.family) == (
        default.device,
        default.engine,
        default.family,
    )


@pytest.mark.parametrize(
    "content,message",
    [
        ("models: []\n", "nonempty"),
        ("models:\n  - {name: x}\n", "model"),
        ("models:\n  - {model: a, colour: red}\n", "unknown fields"),
        ("models:\n  - {model: a, name: x}\n  - {model: b, name: x}\n", "duplicate"),
        ("models:\n  - {model: org1/foo}\n  - {model: org2/foo}\n", "duplicate"),
        ("models:\n  - {model: org/foo}\n  - {model: bar, name: foo}\n", "duplicate"),
        (
            "models:\n  - {model: a, max_num_seqs: 0}\n",
            "max_num_seqs must be at least 1",
        ),
        ("models:\n  - {model: a, dtype: half}\n", "dtype must be one of"),
        (
            "models:\n  - {model: a}\n  - {model: b, profile: exact}\n",
            r"models\[1\]\.profile was removed; batching is on by default; set "
            "max_num_seqs, max_num_batched_tokens, batch_window_ms, "
            "enable_shared_context or dtype instead",
        ),
        (
            "models:\n  - {model: a}\n  - {model: b, memory_budget_gib: 0}\n",
            r"models\[1\]\.memory_budget_gib must be a positive number of GiB",
        ),
    ],
)
def test_malformed_models_files_are_refused(tmp_path, content, message):
    path = tmp_path / "models.yaml"
    path.write_text(content)
    with pytest.raises(SystemExit, match=message):
        config_from_args(build_parser().parse_args(["serve", "--models", str(path)]))


@pytest.mark.parametrize(
    "raw",
    ("0", "0.0", "-1", "-0.5", "true", "false", ".nan", ".inf", "-.inf", '"8"', "[1]"),
)
def test_models_file_rejects_invalid_per_model_memory_budgets(tmp_path, raw):
    path = tmp_path / "models.yaml"
    path.write_text(
        f"models: [{{model: dummy, memory_budget_gib: {raw}}}]\n",
        encoding="utf-8",
    )
    pattern = r"models\[0\]\.memory_budget_gib must be a positive number of GiB$"
    with pytest.raises(ValueError, match=pattern):
        load_models_file(path)
    with pytest.raises(SystemExit, match=pattern):
        config_from_args(
            build_parser().parse_args(
                ["serve", "--models", str(path), "--memory-budget", "8"]
            )
        )


@pytest.mark.parametrize(
    "bad",
    (0, 0.0, -1, True, False, float("nan"), float("inf"), float("-inf"), "8"),
)
def test_serve_config_rejects_invalid_per_model_memory_budgets(bad):
    models = (
        ModelConfig(model="ok"),
        ModelConfig(model="bad", memory_budget_gib=bad),
    )
    with pytest.raises(
        ValueError,
        match=r"^models\[1\]\.memory_budget_gib must be a positive number of GiB$",
    ):
        ServeConfig(models=models, memory_budget_gib=8)


def test_integer_memory_budget_does_not_require_float_conversion(tmp_path):
    budget = 10**310
    path = tmp_path / "models.yaml"
    path.write_text(
        f"models: [{{model: dummy, memory_budget_gib: {budget}}}]\n",
        encoding="utf-8",
    )
    config = ServeConfig(models=load_models_file(path))
    assert config.models[0].memory_budget_gib == budget


def test_models_file_preserves_omitted_null_and_fractional_memory_budgets(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(
        "models:\n"
        "  - {model: /models/omitted, name: omitted}\n"
        "  - {model: /models/null, name: null-budget, memory_budget_gib: null}\n"
        "  - {model: /models/fractional, name: fractional, memory_budget_gib: 1.25}\n",
        encoding="utf-8",
    )
    config = config_from_args(
        build_parser().parse_args(
            ["serve", "--models", str(path), "--memory-budget", "8"]
        )
    )
    assert config.memory_budget_gib == 8.0
    assert [model.memory_budget_gib for model in config.models] == [None, None, 1.25]


@pytest.mark.parametrize(
    "argv",
    [
        ["serve"],
        ["serve", "a", "b", "--revision", "c" * 40],
        ["serve", "a", "--models", "m.yaml"],
        ["serve", "a@" + "b" * 40, "--revision", "c" * 40],
    ],
)
def test_conflicting_model_arguments_are_refused(argv):
    with pytest.raises(SystemExit):
        config_from_args(build_parser().parse_args(argv))


posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="Windows has no passwd database"
)


@posix_only
def test_a_uid_without_a_passwd_entry_gets_a_user_home_and_compile_cache(
    monkeypatch, tmp_path
):
    def missing(uid):
        raise KeyError(f"getpwuid(): uid not found: {uid}")

    monkeypatch.setattr(cli.pwd, "getpwuid", missing)
    monkeypatch.setattr(cli.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.delenv("USER", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "missing"))
    cli.default_identity()
    assert os.environ["USER"] == "vllm-srun"
    assert os.environ["HOME"] == str(tmp_path)
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(tmp_path / "torchinductor")


@posix_only
def test_a_known_uid_keeps_its_environment(monkeypatch):
    monkeypatch.setattr(cli.pwd, "getpwuid", lambda uid: object())
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.setenv("HOME", "/")
    cli.default_identity()
    assert os.environ["HOME"] == "/" and "TORCHINDUCTOR_CACHE_DIR" not in os.environ


def test_windows_keeps_its_environment(monkeypatch):
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.delenv("USER", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.setenv("HOME", "/")
    cli.default_identity()
    assert "USER" not in os.environ and "TORCHINDUCTOR_CACHE_DIR" not in os.environ
    assert os.environ["HOME"] == "/"


def clear_allocator_settings(monkeypatch):
    for name in cli.ALLOCATOR_SETTINGS:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def as_build(monkeypatch, cuda, hip, initialized=False):
    import torch

    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)


def test_a_cuda_build_takes_expandable_segments(monkeypatch):
    clear_allocator_settings(monkeypatch)
    as_build(monkeypatch, cuda="12.8", hip=None)
    cli.expand_cuda_segments()
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"


@pytest.mark.parametrize("name", ["PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"])
def test_an_operators_allocator_setting_is_kept(monkeypatch, name):
    clear_allocator_settings(monkeypatch)
    monkeypatch.setenv(name, "max_split_size_mb:512")
    as_build(monkeypatch, cuda="12.8", hip=None)
    cli.expand_cuda_segments()
    assert os.environ[name] == "max_split_size_mb:512"
    assert not (set(cli.ALLOCATOR_SETTINGS) - {name}) & set(os.environ)


@pytest.mark.parametrize(
    ("cuda", "hip"), [(None, None), (None, "6.4"), ("12.8", "6.4")]
)
def test_cpu_and_rocm_builds_keep_the_default_allocator(monkeypatch, cuda, hip):
    clear_allocator_settings(monkeypatch)
    as_build(monkeypatch, cuda=cuda, hip=hip)
    cli.expand_cuda_segments()
    assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ


def test_an_initialized_cuda_keeps_its_allocator_and_warns(monkeypatch, caplog):
    clear_allocator_settings(monkeypatch)
    as_build(monkeypatch, cuda="12.8", hip=None, initialized=True)
    cli.expand_cuda_segments()
    assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    assert "expandable_segments takes effect only in a new process" in caplog.text

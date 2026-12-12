"""One frontend with startup-only routing and explicit model placement overrides."""

from contextlib import nullcontext
from copy import deepcopy

import pytest
import yaml
from cli import decision_model, execution_platform, runtime_lifecycle
from cli.bootstrap import build_bootstrap_config
from cli.commands import runtime, runtime_mode_config
from cli.commands.runtime_mode_config import (
    ENGINE_ARGUMENTS,
    apply_instance_options,
    validate_model_options,
)
from cli.commands.runtime_serve_config import _prepare_docker_runtime_config
from cli.main import main
from cli.model_revision import builtin_releases
from cli.models import UserConfig
from cli.validator import validate_user_config
from cli.validator_decision_model import engine_args_error
from click.testing import CliRunner
from huggingface_hub import HfApi

MODEL = "vllm-sr/Decision-2.0-Kai-0.6B"


def options(model=None, **kwargs):
    return validate_model_options(
        model=model, revision=kwargs.pop("revision", None), **kwargs
    )


@pytest.mark.parametrize(
    "args,engine",
    [([], False), ([MODEL], False), ([MODEL, "-e"], True), (["--engine"], True)],
)
def test_router_default_and_explicit_engine_share_serve(monkeypatch, args, engine):
    calls = []
    monkeypatch.setattr(runtime, "_execute_serve", lambda *a, **kw: calls.append(kw))
    result = CliRunner().invoke(main, ["serve", *args])
    assert result.exit_code == 0, result.output
    assert calls[0]["engine"] is engine
    if MODEL in args:
        assert calls[0]["model_options"] == {"artifact": MODEL}


def test_no_engine_flag_enables_routing_without_discarding_saved_policy():
    document = {
        "version": "v0.5",
        "recipes": [{"name": "default", "decisions": [{"name": "saved"}]}],
        "listeners": [
            {
                "name": "public",
                "apis": {"chat_completions": {"models": ["router/auto"]}},
            }
        ],
    }
    original = deepcopy(document)
    assert apply_instance_options(document, engine=True)
    assert document["global"]["router"]["enabled"] is False
    assert apply_instance_options(document)
    assert document["global"]["router"]["enabled"] is True
    assert not apply_instance_options(document)
    assert document["recipes"] == original["recipes"]
    assert document["listeners"] == original["listeners"]


def test_engine_bootstrap_has_native_grant_and_no_invented_provider():
    document = {"version": "v0.5", "setup": {"mode": True}}
    apply_instance_options(document, engine=True, model_options=options(MODEL))
    assert "setup" not in document
    assert "providers" not in document and "routing" not in document
    assert document["listeners"][0]["apis"]["systemone"]["models"] == [MODEL]
    assert document["global"]["model_catalog"]["system"]["decision_model"] == {
        "deployment": "primary"
    }
    assert (
        validate_user_config(UserConfig.model_validate(document), log_summary=False)
        == []
    )


@pytest.mark.parametrize("model", ["vllm-sr/d3-turbo", "vllm-sr/d3-ultra"])
def test_a_state_once_d3_serves_at_its_built_in_release_without_the_hub(
    monkeypatch, model
):
    def no_hub(*args, **kwargs):
        raise AssertionError("a built-in model resolves without the Hub")

    monkeypatch.setattr(HfApi, "model_info", no_hub)
    document = {"version": "v0.5", "setup": {"mode": True}}
    apply_instance_options(
        document, engine=True, model_options=options(model), platform="rocm"
    )
    deployment = document["global"]["model_catalog"]["deployments"]["primary"]
    assert deployment["artifact"] == model
    assert deployment["revision"] == builtin_releases()[model]
    assert document["listeners"][0]["apis"]["systemone"]["models"] == [model]


def test_generated_engine_bootstrap_preserves_listener_settings():
    document = build_bootstrap_config()
    original = deepcopy(document["listeners"][0])
    apply_instance_options(document, engine=True, model_options=options(MODEL))
    assert document["listeners"] == [
        {**original, "apis": {"systemone": {"models": [MODEL]}}}
    ]


@pytest.mark.parametrize(
    "overrides",
    [
        {"address": "127.0.0.1", "port": 9999},
        {"api_keys": ["private-test-key"]},
        {"apis": {"chat_completions": {"models": ["vllm-sr/auto"]}}},
        {"apis": {"systemone": {"models": [MODEL]}}},
        {
            "address": "127.0.0.1",
            "port": 9999,
            "api_keys": ["private-test-key"],
            "apis": {"systemone": {"models": [MODEL]}},
        },
    ],
)
def test_engine_setup_preserves_authored_listener_policy(overrides):
    document = build_bootstrap_config()
    document["listeners"][0].update(overrides)
    listeners = deepcopy(document["listeners"])
    apply_instance_options(document, engine=True, model_options=options(MODEL))
    assert "setup" not in document
    assert document["global"]["router"]["enabled"] is False
    assert document["listeners"] == listeners
    assert (
        validate_user_config(UserConfig.model_validate(document), log_summary=False)
        == []
    )


def declaration(resource):
    return {
        "global": {
            "model_catalog": {
                "system": {"decision_model": {"deployment": "chosen"}},
                "deployments": {"chosen": resource},
            }
        },
        "listeners": [{"name": "main", "apis": {"systemone": {"models": ["judge"]}}}],
    }


def selected(document):
    return document["global"]["model_catalog"]["deployments"]["chosen"]


def test_model_only_keeps_placement_engine_args_identity_and_grants():
    replicas = [{"device": "rocm:0"}, {"device": "rocm:1"}]
    document = declaration(
        {
            "provider": "model_runtime",
            "artifact": "old/model",
            "revision": "a" * 40,
            "public_name": "judge",
            "max_num_seqs": 64,
            "dtype": "bfloat16",
            "replicas": replicas,
            "input": {"max_tokens": 4096, "overflow": "window"},
        }
    )
    apply_instance_options(document, model_options=options(MODEL), platform="rocm")
    result = selected(document)
    assert result["artifact"] == MODEL and result["revision"] != "a" * 40
    assert result["replicas"] == replicas
    assert result["max_num_seqs"] == 64 and result["dtype"] == "bfloat16"
    assert result["input"] == {"max_tokens": 4096, "overflow": "window"}
    assert result["public_name"] == "judge"
    assert document["listeners"][0]["apis"]["systemone"]["models"] == ["judge"]


def test_same_artifact_keeps_revision_and_engine_args_when_unspecified():
    document = declaration(
        {
            "provider": "model_runtime",
            "artifact": MODEL,
            "revision": "b" * 40,
            "batch_window_ms": 0.5,
            "device": "cpu",
        }
    )
    apply_instance_options(document, model_options=options(MODEL))
    assert selected(document)["revision"] == "b" * 40
    assert selected(document)["batch_window_ms"] == 0.5


def test_saved_revision_off_the_release_pin_names_the_pin(monkeypatch):
    pin = builtin_releases()[MODEL]
    warnings = []
    monkeypatch.setattr(
        runtime_mode_config.log,
        "warning",
        lambda message, *args: warnings.append(message % args),
    )
    saved = {
        "provider": "model_runtime",
        "artifact": MODEL,
        "revision": "b" * 40,
        "device": "cpu",
    }
    apply_instance_options(declaration(dict(saved)), model_options=options(MODEL))
    assert warnings == [
        f"{MODEL} is served at revision {'b' * 12}, saved in this configuration; "
        f"this vllm-sr pins {pin[:12]}. Serve with --revision {pin[:12]} to switch."
    ]
    warnings.clear()
    apply_instance_options(
        declaration({**saved, "revision": pin}), model_options=options(MODEL)
    )
    apply_instance_options(
        declaration(dict(saved)), model_options=options(MODEL, revision="b" * 40)
    )
    document = declaration(dict(saved))
    apply_instance_options(document, model_options=options(MODEL, revision=pin[:12]))
    assert selected(document)["revision"] == pin
    assert warnings == []


def test_new_multi_gpu_workers_use_available_devices():
    document = {"version": "v0.5"}
    apply_instance_options(
        document,
        model_options=options(MODEL, data_parallel_size=2),
        platform="rocm",
        available_devices=(2, 5),
    )
    result = document["global"]["model_catalog"]["deployments"]["primary"]
    assert result["replicas"] == [{"device": "rocm:2"}, {"device": "rocm:5"}]
    assert "device" not in result
    assert not {"profile", *ENGINE_ARGUMENTS} & set(result)


def test_new_dp_requires_explicit_colocation_when_capacity_is_short():
    with pytest.raises(ValueError, match="available GPUs"):
        apply_instance_options(
            {},
            model_options=options(MODEL, data_parallel_size=4),
            platform="rocm",
            available_devices=(0,),
        )


def test_explicit_host_device_can_repeat_workers_after_mask_mapping():
    requested = options(MODEL, data_parallel_size=4, device_ids="7")
    requested["device_ordinals"] = (0,)
    document = {}
    apply_instance_options(
        document, model_options=requested, platform="rocm", available_devices=(0,)
    )
    result = document["global"]["model_catalog"]["deployments"]["primary"]
    assert result["replicas"] == [{"device": "rocm:0"}] * 4
    assert "data_parallel_size" not in result and "device_ids" not in result


def test_dp_scaling_preserves_existing_placement_order():
    document = declaration(
        {
            "provider": "model_runtime",
            "artifact": MODEL,
            "replicas": [{"device": "cuda:1"}, {"device": "cuda:3"}],
        }
    )
    apply_instance_options(
        document, model_options=options(data_parallel_size=3), platform="cuda"
    )
    assert selected(document)["replicas"] == [
        {"device": "cuda:1"},
        {"device": "cuda:3"},
        {"device": "cuda:1"},
    ]


def test_attached_deployment_is_not_silently_replaced():
    document = declaration(
        {
            "provider": "model_runtime",
            "artifact": MODEL,
            "endpoint": "http://runtime:8100",
        }
    )
    with pytest.raises(ValueError, match="managed default deployment"):
        apply_instance_options(document, model_options=options(MODEL))


@pytest.mark.parametrize(
    "args",
    [
        ["--mode", "engine"],
        ["--model", MODEL],
        ["--decision-model", "primary"],
        ["--device", "cpu"],
        ["--models", "models.yaml"],
        ["--platform", "amd"],
        ["--platform", "nvidia"],
        ["-dp", "0"],
        ["-dp", "65"],
        ["--device-ids", "0,0"],
        ["--device-ids", "-1"],
        ["--runtime-profile", "exact"],
        ["--max-num-seqs", "0"],
        ["--max-num-batched-tokens", "4"],
        ["--batch-window-ms", "-1"],
        ["--dtype", "fp16"],
        ["--encoder-compile=true"],
        ["--encoder-autocast=false"],
        ["--encoder-compile=invalid"],
        ["--encoder-autocast=invalid"],
    ],
)
def test_removed_or_invalid_options_never_reach_startup(monkeypatch, args):
    monkeypatch.setattr(
        runtime,
        "_execute_serve",
        lambda *a, **kw: pytest.fail("invalid command reached startup"),
    )
    result = CliRunner().invoke(main, ["serve", *args])
    assert result.exit_code == 2, result.output


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("name", ["encoder_enable_compile", "encoder_enable_autocast"])
def test_encoder_flag_overrides_only_its_saved_setting(monkeypatch, name, enabled):
    calls = []
    monkeypatch.setattr(runtime, "_execute_serve", lambda *a, **kw: calls.append(kw))
    result = CliRunner().invoke(
        main,
        [
            "serve",
            f"--{'' if enabled else 'no-'}{name.replace('_enable_', '-')}",
        ],
    )
    assert result.exit_code == 0, result.output
    expected = {name: enabled}
    assert calls[0]["model_options"] == expected
    document = build_bootstrap_config()
    other = (
        "encoder_enable_autocast"
        if name == "encoder_enable_compile"
        else "encoder_enable_compile"
    )
    apply_instance_options(document, model_options={other: not enabled})
    apply_instance_options(document, model_options=expected)
    primary = document["global"]["model_catalog"]["deployments"]["primary"]
    assert all(primary[name] is value for name, value in expected.items())
    assert primary[other] is not enabled
    apply_instance_options(document)  # Omitted flags do not reset saved settings.
    assert all(primary[name] is value for name, value in expected.items())
    assert primary[other] is not enabled
    assert (
        validate_user_config(UserConfig.model_validate(document), log_summary=False)
        == []
    )


@pytest.mark.parametrize("dtype", ["auto", "float32", "bfloat16", "float16"])
@pytest.mark.parametrize("name", ["encoder_enable_compile", "encoder_enable_autocast"])
def test_encoder_flags_preserve_explicit_dtype(monkeypatch, name, dtype):
    calls = []
    monkeypatch.setattr(
        runtime,
        "_execute_serve",
        lambda *a, **kw: calls.append(kw),
    )
    result = CliRunner().invoke(
        main, ["serve", "--dtype", dtype, f"--{name.replace('_enable_', '-')}"]
    )
    assert result.exit_code == 0, result.output
    assert calls[0]["model_options"] == {
        "dtype": dtype,
        name: True,
    }


@pytest.mark.parametrize("value", [1, "true", "false"])
@pytest.mark.parametrize("name", ["encoder_enable_compile", "encoder_enable_autocast"])
def test_encoder_flags_reject_non_boolean_config(name, value):
    assert engine_args_error({name: value}) == (f"{name} must be a boolean")


def test_engine_flags_set_the_default_deployments_engine_args(monkeypatch):
    calls = []
    monkeypatch.setattr(runtime, "_execute_serve", lambda *a, **kw: calls.append(kw))
    result = CliRunner().invoke(
        main,
        [
            "serve",
            MODEL,
            "--max-num-seqs",
            "256",
            "--max-num-batched-tokens",
            "16384",
            "--batch-window-ms",
            "0",
            "--dtype",
            "bfloat16",
            "--no-enable-shared-context",
            "--encoder-compile",
            "--no-encoder-autocast",
        ],
    )
    assert result.exit_code == 0, result.output
    assert calls[0]["model_options"] == {
        "artifact": MODEL,
        "max_num_seqs": 256,
        "max_num_batched_tokens": 16384,
        "batch_window_ms": 0.0,
        "dtype": "bfloat16",
        "enable_shared_context": False,
        "encoder_enable_compile": True,
        "encoder_enable_autocast": False,
    }
    document = {"version": "v0.5"}
    apply_instance_options(document, model_options=calls[0]["model_options"])
    primary = document["global"]["model_catalog"]["deployments"]["primary"]
    assert {name: primary[name] for name in ENGINE_ARGUMENTS} == {
        "max_num_seqs": 256,
        "max_num_batched_tokens": 16384,
        "batch_window_ms": 0.0,
        "dtype": "bfloat16",
        "enable_shared_context": False,
        "encoder_enable_compile": True,
        "encoder_enable_autocast": False,
    }
    assert "profile" not in primary


def test_removed_runtime_profile_names_its_replacements(monkeypatch):
    monkeypatch.setattr(
        runtime,
        "_execute_serve",
        lambda *a, **kw: pytest.fail("a removed flag reached startup"),
    )
    result = CliRunner().invoke(main, ["serve", "--runtime-profile", "batching"])
    assert result.exit_code == 2
    assert "--runtime-profile was removed" in result.output
    for flag in ("--max-num-seqs", "--max-num-batched-tokens", "--dtype"):
        assert flag in result.output


def test_help_and_instance_commands_have_no_mode_bypass():
    result = CliRunner().invoke(main, ["serve", "--help"])
    assert result.exit_code == 0
    assert "[MODEL]" in result.output and "--engine" in result.output
    assert (
        "--model " not in result.output
        and "--decision-model" not in result.output
        and "--mode " not in result.output
    )
    assert "--data-parallel-size" in result.output and "--device-ids" in result.output
    assert "--max-num-seqs" in result.output and "--dtype" in result.output
    assert "--runtime-profile" not in result.output
    help_result = CliRunner().invoke(main, ["instance", "--help"])
    assert (
        "deploy" not in help_result.output
        and "controller" not in help_result.output
        and "attach" not in help_result.output
    )


@pytest.mark.parametrize("enabled", ["false", 0, None])
def test_routing_enabled_is_strictly_boolean(enabled):
    with pytest.raises(ValueError, match="enabled must be a boolean"):
        UserConfig.model_validate(
            {"version": "v0.5", "global": {"router": {"enabled": enabled}}}
        )


def test_startup_mode_preserves_source_and_resets_engine_without_flag(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        runtime_lifecycle, "container_status_strict", lambda _: "exited"
    )
    monkeypatch.setattr(runtime_lifecycle, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(
        runtime_lifecycle, "acquire_runtime_lifecycle_lock", lambda **_: nullcontext()
    )
    source = tmp_path / "config.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "listeners": [{"name": "private", "address": "0.0.0.0", "port": 8899}],
                "recipes": [{"name": "default", "strategy": "confidence"}],
                "global": {
                    "services": {"observability": {"tracing": {"enabled": False}}}
                },
            }
        )
    )
    before = source.read_bytes()

    def prepare(engine=False):
        path, setup, lock = _prepare_docker_runtime_config(
            source, None, False, "cpu", (), False, engine=engine
        )
        lock.close()
        assert not setup
        return yaml.safe_load(path.read_text())

    assert prepare(True)["global"]["router"]["enabled"] is False
    router = prepare()
    assert router["global"]["router"]["enabled"] is True
    assert router["recipes"][0]["strategy"] == "confidence"
    assert "apis" not in router["listeners"][0]
    assert source.read_bytes() == before


def test_serve_projects_host_ids_once_and_forwards_the_existing_mask(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(execution_platform.sys, "platform", "linux")
    monkeypatch.setattr(
        execution_platform,
        "_host_devices",
        lambda: {"cuda": (), "rocm": tuple(range(8))},
    )
    monkeypatch.setenv("VLLM_SR_AMD_ROUTER_VISIBLE_DEVICES", "7,3")
    monkeypatch.setattr(decision_model, "host_has_gpu", lambda _: True)
    monkeypatch.setattr(
        runtime_lifecycle, "container_status_strict", lambda _: "exited"
    )
    monkeypatch.setattr(runtime_lifecycle, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(
        runtime_lifecycle, "acquire_runtime_lifecycle_lock", lambda **_: nullcontext()
    )
    source = tmp_path / "config.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "listeners": [
                    {"name": "private", "address": "127.0.0.1", "port": 8899}
                ],
                "global": {
                    "services": {"observability": {"tracing": {"enabled": False}}}
                },
            }
        )
    )
    before = source.read_bytes()
    monkeypatch.setattr(
        runtime, "_resolve_serve_config", lambda *args, **kwargs: (source, False)
    )
    deployed = {}
    monkeypatch.setattr(
        runtime, "_deploy_serve_backend", lambda **kwargs: deployed.update(kwargs)
    )
    result = CliRunner().invoke(
        main,
        [
            "serve",
            MODEL,
            "-e",
            "--platform",
            "rocm",
            "-dp",
            "2",
            "--device-ids",
            "3,7",
            "--config",
            str(source),
        ],
    )
    assert result.exit_code == 0, result.output
    document = yaml.safe_load(deployed["effective_config_path"].read_text())
    primary = document["global"]["model_catalog"]["deployments"]["primary"]
    assert primary["replicas"] == [{"device": "rocm:1"}, {"device": "rocm:0"}]
    assert len(primary["revision"]) == 40
    assert deployed["env_vars"]["ROCR_VISIBLE_DEVICES"] == "7,3"
    assert document["global"]["router"]["enabled"] is False
    assert "apis" not in document["listeners"][0]
    assert source.read_bytes() == before


def test_resource_without_authored_placement_uses_available_gpus():
    document = declaration({"provider": "model_runtime", "artifact": MODEL})
    apply_instance_options(
        document,
        model_options=options(data_parallel_size=2),
        platform="cuda",
        available_devices=(1, 3),
    )
    assert selected(document)["replicas"] == [
        {"device": "cuda:1"},
        {"device": "cuda:3"},
    ]

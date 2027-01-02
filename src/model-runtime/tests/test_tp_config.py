"""Tensor parallel placement is decided before model loading or device discovery."""

import pytest
from vllm_srun.cli import build_parser, config_from_args
from vllm_srun.config import EngineArgs, ModelConfig, ServeConfig, load_models_file
from vllm_srun.errors import PlacementError
from vllm_srun.placement import TPPlacement, parse_device, tp_targets


def _serve(*args):
    return config_from_args(build_parser().parse_args(["serve", *args]))


def _tp(device="npu:3,npu:1", **kwargs):
    return ModelConfig("tp", device=device, tensor_parallel_size=2, **kwargs)


def test_default_stays_local_and_never_infers_width():
    config = _serve("a", "b")
    assert [model.tensor_parallel_size for model in config.models] == [1, 1]
    assert tp_targets(config.models) == {}
    assert tp_targets([ModelConfig("local", device="npu:0,1")]) == {}
    with pytest.raises(PlacementError):
        parse_device("npu:0,1")


@pytest.mark.parametrize(
    ("device", "targets"),
    [
        ("npu:3,npu:1", (3, 1)),
        ("NPU:3, 1", (3, 1)),
        ("CUDA:1, 0", (1, 0)),
        ("cuda:0,cuda:1", (0, 1)),
        ("npu:3,npu:0,npu:2,npu:1", (3, 0, 2, 1)),
        ("npu:3,0,2,1", (3, 0, 2, 1)),
    ],
)
def test_cli_and_yaml_keep_rank_order(tmp_path, device, targets):
    size = len(targets)
    config = _serve(
        "mobius",
        "--device",
        device,
        "--tensor-parallel-size",
        str(size),
        "--engine",
        "native",
        "--dtype",
        "bfloat16",
    )
    path = tmp_path / "models.yaml"
    path.write_text(
        f"models:\n  - model: mobius\n    device: '{device}'\n"
        f"    tensor_parallel_size: {size}\n    engine: native\n    dtype: bfloat16\n"
    )
    other = _serve("--models", str(path))
    assert (
        tp_targets(config.models)
        == tp_targets(other.models)
        == {0: TPPlacement(0, device.split(":")[0].lower(), targets)}
    )


def test_null_yaml_width_inherits_only_for_one_model(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text("models: [{model: m, tensor_parallel_size: null}]\n")
    assert load_models_file(path)[0].tensor_parallel_size == 1
    config = _serve(
        "--models", str(path), "--tensor-parallel-size", "2", "--device", "npu:1,0"
    )
    assert tp_targets(config.models) == {0: TPPlacement(0, "npu", (1, 0))}


def test_multiple_models_must_select_width_per_model(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(
        "models:\n  - {model: a, device: cpu}\n"
        "  - {model: b, device: 'npu:3,1', tensor_parallel_size: 2}\n"
    )
    assert tp_targets(_serve("--models", str(path)).models) == {
        1: TPPlacement(1, "npu", (3, 1))
    }
    for args in (("a", "b"), ("--models", str(path))):
        with pytest.raises(SystemExit, match="--tensor-parallel-size"):
            _serve(*args, "--tensor-parallel-size", "2")
    path.write_text("tensor_parallel_size: 2\nmodels: [{model: a}, {model: b}]\n")
    with pytest.raises(ValueError, match="on each model"):
        load_models_file(path)


@pytest.mark.parametrize("value", [True, False, 0, -1, 2.0, "2", 3, 8])
def test_invalid_width_from_python_and_yaml(tmp_path, value):
    model = ModelConfig("m", tensor_parallel_size=value)
    with pytest.raises(ValueError, match="tensor_parallel_size"):
        ServeConfig(models=(model,))
    path = tmp_path / "models.yaml"
    path.write_text(f"models: [{{model: m, tensor_parallel_size: {value!r}}}]\n")
    with pytest.raises(ValueError, match=r"models\[0\].*tensor_parallel_size"):
        load_models_file(path)


@pytest.mark.parametrize("value", ["true", "0", "-1", "2.0", "3"])
def test_cli_rejects_invalid_width(value):
    with pytest.raises(SystemExit):
        _serve("m", "--tensor-parallel-size", value)


@pytest.mark.parametrize(
    "bad",
    [
        "auto",
        "npu",
        "npu:1",
        "npu:3,2,1",
        "npu:1,01",
        "npu:1,npu:1",
        "npu:0,-1",
        "npu:0,",
        "0,1",
        "npu:0,cuda:1",
        "cuda:0,npu:1",
        "cuda:0,cuda:0",
        "cuda:0,-1",
        "cpu:0,1",
        ["npu:0", "npu:1"],
    ],
)
def test_explicit_distinct_group_required(bad):
    with pytest.raises(ValueError, match=r"models\[0\]"):
        tp_targets([_tp(bad)])


def test_cuda_width_and_device_ownership():
    cuda = _tp("cuda:0,1")
    with pytest.raises(ValueError, match="explicit devices"):
        tp_targets([ModelConfig("m", device="cuda:0,1,2,3", tensor_parallel_size=4)])
    with pytest.raises(ValueError, match="overlap on cuda:1"):
        tp_targets([cuda, ModelConfig("local", device="cuda:1")])
    with pytest.raises(ValueError, match="disjoint"):
        tp_targets([cuda, ModelConfig("local", device="cuda")])
    assert tp_targets([cuda, _tp("npu:0,1")]) == {
        0: TPPlacement(0, "cuda", (0, 1)),
        1: TPPlacement(1, "npu", (0, 1)),
    }


def test_effective_engine_and_dtype_are_checked(tmp_path):
    with pytest.raises(ValueError, match="engine"):
        tp_targets([_tp(engine="vllm")])
    with pytest.raises(ValueError, match="dtype"):
        tp_targets([_tp(dtype="float16")])
    defaults = EngineArgs(dtype="float32")
    with pytest.raises(ValueError, match="dtype"):
        ServeConfig(models=(_tp(),), engine_args=defaults)
    with pytest.raises(SystemExit, match="dtype"):
        _serve(
            "m",
            "--tensor-parallel-size",
            "2",
            "--device",
            "npu:0,1",
            "--dtype",
            "float32",
        )
    path = tmp_path / "models.yaml"
    path.write_text(
        "models:\n  - {model: m, tensor_parallel_size: 2, device: 'npu:0,1', "
        "dtype: auto}\n"
    )
    models = load_models_file(path, defaults)
    config = ServeConfig(models=models, engine_args=defaults)
    assert tp_targets(config.models) == {0: TPPlacement(0, "npu", (0, 1))}


@pytest.mark.parametrize("local_first", [True, False])
@pytest.mark.parametrize("device", ["auto", "auto:1", "npu", "npu:01", "alias:0"])
def test_local_placement_must_be_disjoint_in_both_orders(local_first, device):
    local = ModelConfig("local", device=device)
    with pytest.raises(ValueError, match=r"overlap|disjoint"):
        tp_targets([local, _tp()] if local_first else [_tp(), local])


def test_disjoint_groups_and_explicit_neighbors():
    cpu = ModelConfig("cpu", device="cpu")
    local = ModelConfig("local", device="npu:4")
    assert tp_targets([cpu, _tp(), _tp("npu:0,2"), local]) == {
        1: TPPlacement(1, "npu", (3, 1)),
        2: TPPlacement(2, "npu", (0, 2)),
    }
    assert tp_targets([_tp(), cpu]) == {0: TPPlacement(0, "npu", (3, 1))}
    assert tp_targets([local, local, _tp()]) == {2: TPPlacement(2, "npu", (3, 1))}
    with pytest.raises(ValueError, match="overlap on npu:3"):
        tp_targets([_tp(), _tp("npu:2,3")])


@pytest.mark.parametrize(
    ("name", "value", "override"),
    [
        ("batch_invariant", True, False),
        ("enable_shared_context", True, False),
        ("layer_yield_tokens", 16, 0),
    ],
)
def test_incompatible_inherited_options_fail_before_loading(name, value, override):
    defaults = EngineArgs(**{name: value})
    with pytest.raises(ValueError, match=name):
        ServeConfig(models=(_tp(),), engine_args=defaults)
    config = ServeConfig(models=(_tp(**{name: override}),), engine_args=defaults)
    assert tp_targets(config.models)[0].devices == (3, 1)

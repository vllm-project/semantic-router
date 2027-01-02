"""Public placement, package checks and HTTP admission for text TP."""

import os
from dataclasses import replace
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient
from vllm_srun.api.app import create_app
from vllm_srun.cli import build_parser, config_from_args
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.errors import UnsupportedArgumentError
from vllm_srun.families.mobius.family import GOLDEN_QUESTIONS, GOLDEN_STATE
from vllm_srun.parallel import deployment
from vllm_srun.runtime import Runtime
from vllm_srun.testing.mobius import write_fixture

from .conftest import QUESTIONS, STATE
from .test_runtime_group_binding import PAIR, Replica, group_runtime, pair_binding


def _group(path):
    return ModelConfig(
        model=str(path), name="group", device="npu:3,1", tensor_parallel_size=2
    )


def test_startup_card_omits_unresolved_group_limits():
    class InspectStartup(Replica):
        def start(self, **kwargs):
            card = rt.lookup("pair").card([])
            assert card["status"] == "loading" and not card["ready"]
            assert "engine_args" not in card
            assert "numerics" not in card
            return super().start(**kwargs)

    rt = group_runtime(InspectStartup)
    try:
        rt.load()
        card = rt.lookup("pair").card([])
        assert card["ready"] and card["engine_args"]["max_num_batched_tokens"] == 32
    finally:
        assert not rt.stop()


@pytest.mark.parametrize("group_first", [True, False])
def test_configured_group_beside_a_cpu_model(monkeypatch, qwen3_package, group_first):
    # Replace only the deployment matrix and worker factory. Keep the real
    # resolver, local placement, scheduler, readiness and ASGI entry points.
    group = _group(qwen3_package)
    local = ModelConfig(model=str(qwen3_package), name="local", device="cpu")
    owners = []

    def build(family, package, target, budget, dtype):
        assert target.devices == (3, 1) and budget == 40
        assert target.accelerator == "npu"
        assert target.replica_id == (0 if group_first else 1)
        assert package.ref.root == qwen3_package
        owners.append(Replica())
        return pair_binding(owners[-1])

    monkeypatch.setattr(deployment, "create_binding", build)
    models = (group, local) if group_first else (local, group)
    rt = Runtime(ServeConfig(models=models, offline=True, memory_budget_gib=40))
    try:
        rt.start(background=False)
        assert rt.lookup("group").model is None
        assert rt.lookup("local").model is not None
        client = TestClient(create_app(rt))
        assert client.get("/health").status_code == 200
        response = client.post(
            "/v1/decisions",
            json={"model": "local", "state": STATE, "questions": QUESTIONS},
        )
        assert response.status_code == 200
        result = client.post("/v1/classify", json={"model": "group", **PAIR})
        assert result.status_code == 200
        assert result.json()["results"] == [11, 22]
    finally:
        assert not rt.stop()
    assert len(owners) == 1 and owners[0].closed


@pytest.mark.parametrize("device", ["npu:3,1", "cuda:0,1"])
def test_unsupported_checkpoint_fails_before_workers(qwen3_package, device):
    model = replace(_group(qwen3_package), device=device)
    config = ServeConfig(models=(model,), offline=True)
    with pytest.raises(ValueError, match="conflicting"):
        Runtime(config, group_bindings={"group": lambda: pair_binding(Replica())})
    rt = Runtime(config)
    try:
        with pytest.raises(UnsupportedArgumentError, match="pinned MOBIUS"):
            rt.load()
        assert rt.lookup("group").binding is None
    finally:
        assert not rt.stop()


@pytest.mark.parametrize(
    "placement",
    [["--device", "cpu"], ["--device", "npu:0,1", "--tensor-parallel-size", "2"]],
)
def test_mobius_max_model_len_fails_without_retry(tmp_path, placement):
    package = write_fixture(tmp_path / "mobius")
    args = build_parser().parse_args(
        ["serve", str(package), "--offline", "--max-model-len", "128", *placement]
    )
    rt = Runtime(replace(config_from_args(args), load_retry_seconds=0))
    served = rt.lookup(None)
    try:
        with patch.object(served, "load", wraps=served.load) as load:
            rt.start(background=True)
            assert not rt.wait(timeout=60)
            load.assert_called_once_with()
        health = TestClient(create_app(rt)).get("/health")
        assert health.status_code == 503
        assert health.json()["status"] == "failed"
        assert health.json()["reason"] == (
            "UnsupportedArgumentError: max_model_len applies to Decision models "
            "only, not mobius"
        )
        assert served.binding is None
    finally:
        assert not rt.stop()


@pytest.mark.npu
@pytest.mark.prod_weights
@pytest.mark.skipif(
    os.getenv("SR_TEST_NPU") != "1" or not os.getenv("SR_MOBIUS_PATH"),
    reason="requires assigned NPUs and the pinned MOBIUS-1 release",
)
def test_text_service_from_cli():
    _check_service("npu", int(os.environ.get("SR_TEST_TP_SIZE", "2")))


@pytest.mark.gpu
@pytest.mark.prod_weights
@pytest.mark.skipif(
    os.getenv("SR_TEST_GPU") != "1" or not os.getenv("SR_MOBIUS_PATH"),
    reason="requires two assigned CUDA GPUs and the pinned MOBIUS-1 release",
)
def test_cuda_text_service_from_cli():
    _check_service("cuda", 2)


def _check_service(accelerator, size):
    label = accelerator + ":" + ",".join(map(str, reversed(range(size))))
    config = config_from_args(
        build_parser().parse_args(
            [
                "serve",
                os.environ["SR_MOBIUS_PATH"],
                "--offline",
                "--device",
                label,
                "--tensor-parallel-size",
                str(size),
            ]
        )
    )
    rt = Runtime(replace(config, exit_on_device_error=False))
    try:
        rt.start(background=False)
        client = TestClient(create_app(rt))
        assert client.get("/health").status_code == 200
        card = client.get("/v1/models").json()["data"][0]
        assert card["device"] == label
        assert card["modalities"] == ["text"]
        if accelerator == "cuda":
            assert card["golden"] == {
                "status": "unverified",
                "reference": None,
                "checked": 0,
                "matched": 0,
            }
        else:
            assert card["golden"] == {
                "status": "matched",
                "reference": "npu:Ascend910B2",
                "checked": 6,
                "matched": 6,
            }
        response = client.post(
            "/v1/decisions",
            json={"state": GOLDEN_STATE, "questions": GOLDEN_QUESTIONS},
        )
        assert response.status_code == 200
        assert response.json()["answers"]["domain"]["choice"] == "code"
    finally:
        assert not rt.stop()

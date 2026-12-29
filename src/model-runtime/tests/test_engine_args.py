"""Engine arguments: how a served model's arguments reach its batcher, its engine and its card."""

from __future__ import annotations

import asyncio
import shutil

import pytest
from starlette.testclient import TestClient
from vllm_srun import dtypes
from vllm_srun import runtime as runtime_module
from vllm_srun.accel import onednn
from vllm_srun.api.app import create_app
from vllm_srun.config import (
    DEFAULT_MAX_NUM_SEQS,
    EngineArgs,
    ModelConfig,
    ServeConfig,
    load_models_file,
)
from vllm_srun.engines.native.engine import NativeEngine
from vllm_srun.errors import RuntimeServiceError, VerificationError
from vllm_srun.families.task_heads import family as task_heads
from vllm_srun.heads.task import identical
from vllm_srun.plugins.base import BackboneSpec, DtypePolicy, ModelSpec, SurfaceRequest
from vllm_srun.runtime import Runtime
from vllm_srun.testing.fixtures import write_fixture

from .conftest import QUESTIONS, STATE

DECISION2_GPU = DtypePolicy(approximate_kernels=True)
DECISION3 = DtypePolicy(
    autocast=None,
    bf16_resident=False,
    gpu_weights="bfloat16",
    approximate_kernels=True,
    approximate_accelerators=frozenset({"npu:ascend910_93"}),
    approximate_cpu_kernels=frozenset({"linear"}),
)
TASK_HEADS = DtypePolicy(
    weights="float32", autocast=None, head="float32", bf16_resident=False
)


def spec(policy, variants=None):
    return ModelSpec(
        "tiny",
        BackboneSpec("qwen3", {}, ()),
        policy,
        max_input_tokens=512,
        kernel_variants=variants or {},
    )


@pytest.mark.parametrize(
    "policy, gpu, published",
    [
        (DECISION2_GPU, True, "bfloat16"),
        (DECISION2_GPU, False, "float32"),
        (DECISION3, True, "bfloat16"),
        (DECISION3, False, "float32"),
        (TASK_HEADS, True, "float32"),
        (TASK_HEADS, False, "float32"),
    ],
)
def test_auto_and_the_published_precision_keep_the_familys_policy(
    policy, gpu, published
):
    assert dtypes.published(policy, gpu) == published
    for dtype in ("auto", published):
        assert dtypes.resolve(dtype, policy, gpu) == "auto"
        kept = spec(policy, {"linear": onednn.PACKED})
        assert dtypes.apply(kept, dtype, gpu) is kept


def test_another_dtype_holds_every_weight_in_it_with_the_reference_kernels():
    consented = DtypePolicy(
        autocast=None,
        bf16_resident=False,
        reduced_cpu="float32-packed",
        approximate_kernels=True,
    )
    applied = dtypes.apply(
        spec(consented, {"linear": onednn.PACKED}), "bfloat16", False
    )
    assert applied.dtype == DtypePolicy(
        autocast=None,
        bf16_resident=False,
        gpu_weights="bfloat16",
        cpu_weights="bfloat16",
    )
    assert applied.kernel_variants == {}
    assert dtypes.apply(spec(DECISION3), "float32", True).dtype == DtypePolicy(
        autocast=None, bf16_resident=False
    )


def test_decision3_runs_bf16_on_a_gpu_and_fp32_on_a_cpu(d3_text_package, tmp_path):
    from vllm_srun.families.decision3.family import Decision3Family
    from vllm_srun.plugins.base import PackageRef
    from vllm_srun.testing.decision3 import write_quantized_fixture

    family = Decision3Family()

    def policy(package):
        return family.describe(family.verify(PackageRef(package))).dtype

    released = policy(d3_text_package)
    assert released == DECISION3
    # The BF16 consent is scoped to ascend910_93: 950DT's verdict keeps these
    # packages exact there, 910B1 has no record, and GPUs keep the base's off.
    assert released.consents_on("npu", False, "ascend910_93") is True
    assert released.consents_on("npu", False, "ascend950dt") is False
    assert released.consents_on("npu", False, "ascend910b") is False
    assert released.consents_on("cuda", False, "sm_90") is False
    assert released.consents_on("rocm", False, "gfx942") is False
    assert dtypes.resolve("bfloat16", released, True) == "auto"
    assert dtypes.resolve("float32", released, False) == "auto"
    assert dtypes.resolve("bfloat16", released, False) == "bfloat16"
    # A quantized package's format holds BF16 activations on a CPU too.
    int4 = policy(write_quantized_fixture(d3_text_package, tmp_path / "int4"))
    assert dtypes.published(int4, True) == dtypes.published(int4, False) == "bfloat16"
    assert int4.approximate_kernels and int4.approximate_accelerators is None
    assert int4.approximate_cpu_kernels is False


def serve(package, **args):
    runtime = Runtime(
        ServeConfig(
            models=(ModelConfig(model=str(package), device="cpu", **args),),
            result_cache_entries=0,
        )
    )
    runtime.start(background=False)
    return runtime


def recorded_loads(monkeypatch):
    loads = []
    read = NativeEngine.read

    def recording(self, spec, accelerator, device, options):
        loads.append((spec, options))
        return read(self, spec, accelerator, device, options)

    monkeypatch.setattr(NativeEngine, "read", recording)
    return loads


def test_the_published_precision_runs_the_consented_kernels_and_copies(
    qwen3_package, monkeypatch
):
    loads = recorded_loads(monkeypatch)
    runtime = serve(qwen3_package)
    try:
        ((loaded, options),) = loads
        assert not options.exact_kernels_only and options.reduced_precision
        assert loaded.dtype == DECISION2_GPU
        served = runtime.served[0]
        assert served.dtype == "auto" and served.precision == "float32"
        assert served.health.golden.detail is None
    finally:
        runtime.stop()


def test_another_dtype_is_served_and_named_without_golden_references(
    qwen3_package, monkeypatch
):
    loads = recorded_loads(monkeypatch)
    runtime = serve(qwen3_package, dtype="bfloat16")
    try:
        ((loaded, options),) = loads
        assert options.exact_kernels_only and not options.reduced_precision
        assert (
            loaded.dtype.cpu_weights == "bfloat16"
            and not loaded.dtype.approximate_kernels
        )
        served = runtime.served[0]
        card = served.card([])
        assert (
            card["dtype"] == "bfloat16" and card["engine_args"]["dtype"] == "bfloat16"
        )
        assert card["numerics"] == "approximate"
        golden = served.health.golden
        assert golden.status == "unverified"
        assert (
            golden.detail
            == "golden references are recorded at --dtype auto, not bfloat16"
        )
        status, body = asyncio.run(
            runtime.call(
                "decisions",
                {
                    "state": STATE,
                    "questions": QUESTIONS,
                    "options": {"return_meta": True},
                },
            )
        )
        assert status == 200 and body["meta"]["dtype"] == "bfloat16"
        assert list(body["answers"]) == list(QUESTIONS)
    finally:
        runtime.stop()


@pytest.mark.parametrize("override", ["none", "model", "process"])
def test_placement_estimates_the_dtype_a_model_or_the_process_asks_for(
    qwen3_package, monkeypatch, override
):
    import vllm_srun.runtime as runtime_module
    from vllm_srun.accel.cuda import CUDAAccelerator
    from vllm_srun.accel.rocm import ROCmAccelerator
    from vllm_srun.errors import PlacementError
    from vllm_srun.placement import ACTIVATION_RESERVE, place
    from vllm_srun.plugins.base import DeviceInfo

    gpu = DeviceInfo("rocm", 0, "AMD Instinct MI300X", 192 << 30, 180 << 30, True)
    monkeypatch.setattr(ROCmAccelerator, "available", lambda self: True)
    monkeypatch.setattr(ROCmAccelerator, "devices", lambda self: [gpu])
    monkeypatch.setattr(CUDAAccelerator, "available", lambda self: False)
    placed = []

    def placing(spec, device, parameters, *args):
        placed.append((parameters, place(spec, device, parameters, *args)))
        raise PlacementError("placed")  # this host has no GPU to load the weights on

    monkeypatch.setattr(runtime_module, "place", placing)
    model = ModelConfig(
        model=str(qwen3_package),
        device="rocm:0",
        dtype="float32" if override == "model" else None,
    )
    process = EngineArgs(dtype="float32" if override == "process" else "auto")
    runtime = Runtime(ServeConfig(models=(model,), engine_args=process))
    with pytest.raises(PlacementError, match="placed"):
        runtime.load()
    ((parameters, placement),) = placed
    fp32 = 4 * parameters + ACTIVATION_RESERVE
    if override == "none":
        assert placement.estimated_bytes < fp32
    else:
        assert placement.estimated_bytes == fp32


def test_float16_needs_a_gpu(qwen3_package):
    runtime = Runtime(
        ServeConfig(
            models=(
                ModelConfig(model=str(qwen3_package), device="cpu", dtype="float16"),
            )
        )
    )
    with pytest.raises(
        RuntimeError, match="float16 runs on GPUs; use bfloat16 or float32 on a CPU"
    ):
        runtime.start(background=False)
    runtime.stop()


def test_a_models_own_engine_arguments_reach_its_batcher_and_scheduler(
    qwen3_package, monkeypatch
):
    # Layer yields run on CUDA only; the CPU stands in to carry the setting through.
    monkeypatch.setattr(runtime_module, "LAYER_YIELD_ACCELERATORS", {"cpu"})
    runtime = Runtime(
        ServeConfig(
            models=(
                ModelConfig(
                    model=str(qwen3_package),
                    name="own",
                    device="cpu",
                    max_num_seqs=3,
                    batch_window_ms=0.0,
                    layer_yield_tokens=2048,
                ),
                ModelConfig(model=str(qwen3_package), name="process", device="cpu"),
            ),
            engine_args=EngineArgs(max_num_batched_tokens=1024, batch_window_ms=5.0),
        )
    )
    runtime.start(background=False)
    try:
        own, process = runtime.served
        assert own.scheduler.batcher.max_num_seqs == 3
        assert own.scheduler.batcher.max_num_batched_tokens == 1024
        assert own.scheduler.limits.batch_window_ms == 0.0
        assert own.scheduler.limits.layer_yield_tokens == 2048
        assert process.scheduler.limits.layer_yield_tokens == 0
        assert process.scheduler.batcher.max_num_seqs == DEFAULT_MAX_NUM_SEQS
        assert process.scheduler.limits.batch_window_ms == 5.0
        assert own.card([])["engine_args"] == {
            "max_num_seqs": 3,
            "max_num_batched_tokens": 1024,
            "batch_window_ms": 0.0,
            "dtype": "auto",
            "enable_shared_context": True,
            "max_model_len": None,
            "layer_yield_tokens": 2048,
            "batch_invariant": False,
            "merge_lora": [],
        }
    finally:
        runtime.stop()


def test_shared_context_defaults_on_for_decision2_and_can_be_switched_off(
    qwen3_package,
):
    runtime = serve(qwen3_package, enable_shared_context=False)
    try:
        served = runtime.served[0]
        assert not served.shared and served.scheduler.batcher.shared is None
    finally:
        runtime.stop()
    runtime = serve(qwen3_package)
    try:
        assert runtime.served[0].shared
    finally:
        runtime.stop()


def test_task_heads_keep_shared_context_off_and_report_exact_numerics_where_batch_invariant(
    tmp_path,
):
    package = write_fixture(tmp_path / "heads", family="task_heads")
    runtime = serve(package)
    try:
        served = runtime.served[0]
        assert not served.shared
        if served.model.batch_invariant:
            assert served.numerics == "exact"
        else:
            # no packed linear on this host, or the load-time probes found the
            # packed products or the whole forward moving with the batch
            assert served.numerics == "approximate"
    finally:
        runtime.stop()


def test_a_task_model_is_exact_where_its_packed_linears_and_forward_are_invariant(
    tmp_path, monkeypatch
):
    if not onednn.available():
        pytest.skip("oneDNN's packed linear needs an x86 CPU")
    monkeypatch.setattr(onednn, "invariant", lambda layers: True)
    monkeypatch.setattr(task_heads, "batch_invariant", lambda model, vocab: True)
    package = write_fixture(tmp_path / "heads", family="task_heads")
    runtime = serve(package)
    try:
        served = runtime.served[0]
        assert served.model.engine_model.batch_invariant
        assert served.model.batch_invariant
        assert served.numerics == "exact"
    finally:
        runtime.stop()


def test_a_task_model_is_approximate_where_its_packed_linears_are_not_invariant(
    tmp_path, monkeypatch
):
    if not onednn.available():
        pytest.skip("oneDNN's packed linear needs an x86 CPU")
    monkeypatch.setattr(onednn, "invariant", lambda layers: False)
    package = write_fixture(tmp_path / "heads", family="task_heads")
    runtime = serve(package)
    try:
        served = runtime.served[0]
        assert not served.model.engine_model.batch_invariant
        assert not served.model.batch_invariant
        assert served.numerics == "approximate"
    finally:
        runtime.stop()


@pytest.mark.parametrize("family", ["decision2", "vela3"])
def test_batch_invariant_runs_each_row_alone_where_a_batch_moves_an_answer(
    family, tmp_path
):
    runtime = serve(
        write_fixture(tmp_path / family, family=family), batch_invariant=True
    )
    try:
        served = runtime.served[0]
        assert not served.model.batch_invariant and not served.shared
        assert served.scheduler.batcher.max_num_seqs == 1
        assert served.numerics == "exact"
        assert served.card([])["engine_args"]["batch_invariant"]
        plans = [
            served.model.plan_surface(
                golden["surface"],
                SurfaceRequest(golden["surface"], golden["body"], None, False, 0.0),
            )
            for golden in served.family.golden(served.package)
        ]
        alone = [served.submit_items(plan.items, None).result() for plan in plans]
        futures = served.submit_items_group(
            [plan.items for plan in plans], [None] * len(plans)
        )
        assert identical(alone, [future.result() for future in futures])
    finally:
        runtime.stop()


def test_batch_invariant_merges_requests_where_rows_answer_alike(
    qwen3_package, monkeypatch
):
    monkeypatch.setattr(runtime_module, "answers_alike", lambda *args: True)
    loads = recorded_loads(monkeypatch)
    runtime = serve(qwen3_package, batch_invariant=True)
    try:
        ((_, options),) = loads
        assert options.batch_invariant and options.exact_kernels_only
        assert not options.reduced_precision
        served = runtime.served[0]
        assert served.model.batch_invariant and not served.shared
        assert served.scheduler.batcher.max_num_seqs == DEFAULT_MAX_NUM_SEQS
        assert served.numerics == "exact"
    finally:
        runtime.stop()


def test_max_model_len_lowers_a_decision_models_input_limit(qwen3_package):
    runtime = serve(qwen3_package, max_model_len=1000)
    try:
        card = runtime.served[0].card([])
        assert card["limits"]["max_input_tokens"] == 1000
        assert card["engine_args"]["max_model_len"] == 1000
    finally:
        runtime.stop()


def test_without_max_model_len_the_package_limit_stands(qwen3_package):
    runtime = serve(qwen3_package)
    try:
        card = runtime.served[0].card([])
        assert card["limits"]["max_input_tokens"] == 2048
        assert card["engine_args"]["max_model_len"] is None
    finally:
        runtime.stop()


def refused(package, max_model_len):
    runtime = Runtime(
        ServeConfig(
            models=(
                ModelConfig(
                    model=str(package), device="cpu", max_model_len=max_model_len
                ),
            )
        )
    )
    try:
        with pytest.raises(RuntimeError) as error:
            runtime.start(background=False)
    finally:
        runtime.stop()
    return str(error.value)


def test_max_model_len_may_equal_but_not_exceed_the_package_limit(qwen3_package):
    runtime = serve(qwen3_package, max_model_len=2048)
    try:
        assert runtime.served[0].card([])["limits"]["max_input_tokens"] == 2048
    finally:
        runtime.stop()
    assert refused(qwen3_package, 2049) == (
        "max_model_len 2049 is above Decision-2.0-Tiny-Qwen3's limit of 2048 tokens"
    )


def load_in_background(package, monkeypatch, fail_first=None, **args):
    """A runtime loading ``package`` in the background, its client, and the ``/health`` body each load attempt began with.

    ``fail_first`` is raised by the first attempt in place of the load.
    """
    import vllm_srun.runtime as runtime_module

    runtime = Runtime(
        ServeConfig(
            models=(ModelConfig(model=str(package), device="cpu", **args),),
            load_retry_seconds=0.01,
        )
    )
    client = TestClient(create_app(runtime))
    load = runtime_module.ServedModel.load
    attempts = []

    def attempt(self):
        attempts.append(client.get("/health").json())
        if fail_first is not None and len(attempts) == 1:
            raise fail_first
        return load(self)

    monkeypatch.setattr(runtime_module.ServedModel, "load", attempt)
    runtime.start(background=True)
    return runtime, client, attempts


def test_a_max_model_len_above_the_package_limit_fails_after_one_attempt(
    qwen3_package, monkeypatch
):
    runtime, client, attempts = load_in_background(
        qwen3_package, monkeypatch, max_model_len=2049
    )
    try:
        assert not runtime.wait(timeout=60)
        assert len(attempts) == 1
        health = client.get("/health")
        assert health.status_code == 503
        assert (health.json()["status"], health.json()["reason"]) == (
            "failed",
            "UnsupportedArgumentError: max_model_len 2049 is above "
            "Decision-2.0-Tiny-Qwen3's limit of 2048 tokens",
        )
    finally:
        runtime.stop()


def test_a_transient_load_failure_is_still_retried(qwen3_package, monkeypatch):
    runtime, client, attempts = load_in_background(
        qwen3_package,
        monkeypatch,
        fail_first=RuntimeError("the download was interrupted"),
    )
    try:
        assert runtime.wait(timeout=60)
        assert len(attempts) == 2
        assert (attempts[1]["status"], attempts[1]["reason"]) == (
            "loading",
            "retrying after RuntimeError: the download was interrupted "
            "(attempt 1 of 5)",
        )
        assert client.get("/health").status_code == 200
    finally:
        runtime.stop()


def test_a_failed_golden_check_names_a_max_model_len_below_its_questions(
    qwen3_package,
):
    runtime = Runtime(
        ServeConfig(
            models=(
                ModelConfig(model=str(qwen3_package), device="cpu", max_model_len=128),
            )
        )
    )
    try:
        with pytest.raises(
            VerificationError,
            match="golden answers are malformed; max_model_len 128 may be below "
            "the length of the model's golden questions",
        ):
            runtime.start(background=False)
    finally:
        runtime.stop()


def test_max_model_len_is_refused_for_a_model_that_is_not_a_decision_model(tmp_path):
    from vllm_srun.testing.vela2 import write_encoder_package

    package = write_encoder_package(tmp_path / "vela2")
    assert refused(package, 128) == (
        "max_model_len applies to Decision models only, not vela2"
    )


# A question prompt of 482 tokens on the Decision 3 text fixture.
LONG_STATE = "x " * 150


def test_a_question_over_max_model_len_fails_with_max_length_exceeded(
    d3_text_package,
):
    runtime = serve(d3_text_package, max_model_len=400)
    try:
        model = runtime.served[0].model
        assert model.length_error(400) is None
        assert model.length_error(401).code == "max_length_exceeded"
        question = {"q": QUESTIONS["reasoning"]}
        status, body = asyncio.run(
            runtime.call("decisions", {"state": LONG_STATE, "questions": question})
        )
        assert status == 200
        assert body["answers"]["q"]["error"] == "max_length_exceeded"
        status, body = asyncio.run(
            runtime.call("decisions", {"state": STATE, "questions": question})
        )
        assert status == 200 and "error" not in body["answers"]["q"]
    finally:
        runtime.stop()


def test_system_one_refuses_a_question_over_the_process_max_model_len(
    d3_text_package,
):
    runtime = Runtime(
        ServeConfig(
            models=(ModelConfig(model=str(d3_text_package), device="cpu"),),
            engine_args=EngineArgs(max_model_len=400),
            result_cache_entries=0,
        )
    )
    runtime.start(background=False)
    try:
        client = TestClient(create_app(runtime, systemone_schema="vllm-sr/4.0"))
        question = {"q": QUESTIONS["reasoning"]}
        response = client.post(
            "/v1/systemone", json={"state": LONG_STATE, "questions": question}
        )
        assert response.status_code == 400
        assert response.json()["error"]["question_error"] == "max_length_exceeded"
        response = client.post(
            "/v1/systemone", json={"state": STATE, "questions": question}
        )
        assert response.status_code == 200
    finally:
        runtime.stop()


@pytest.mark.parametrize(
    "models",
    [
        (
            ModelConfig(model="facebook/opt-125m", device="cpu"),
            ModelConfig(model="facebook/opt-125m", device="cpu"),
        ),
        (
            ModelConfig(model="org1/qwen-2.5-7b", device="cpu"),
            ModelConfig(model="org2/qwen-2.5-7b", device="cpu"),
        ),
        (
            ModelConfig(model="org/foo", device="cpu"),
            ModelConfig(model="bar", name="foo", device="cpu"),
        ),
        (
            ModelConfig(model="bar", name="foo", device="cpu"),
            ModelConfig(model="org/foo", device="cpu"),
        ),
    ],
)
def test_runtime_rejects_duplicate_and_colliding_model_names(models):
    with pytest.raises(ValueError, match="served model names must be unique"):
        Runtime(ServeConfig(models=models))


def test_runtime_accepts_distinct_explicit_names_for_same_model():
    models = (
        ModelConfig(model="facebook/opt-125m", name="opt-0", device="cpu"),
        ModelConfig(model="facebook/opt-125m", name="opt-1", device="cpu"),
    )
    runtime = Runtime(ServeConfig(models=models))
    assert [served.label for served in runtime.served] == ["opt-0", "opt-1"]
    assert set(runtime.health.describe().keys()) == {"opt-0", "opt-1"}


@pytest.mark.parametrize(
    "content,expected_name",
    [
        (
            "models:\n  - model: org1/qwen-2.5-7b\n  - model: org2/qwen-2.5-7b\n",
            "qwen-2.5-7b",
        ),
        (
            "models:\n  - model: org/foo\n  - model: bar\n    name: foo\n",
            "foo",
        ),
        (
            "models:\n  - model: bar\n    name: foo\n  - model: org/foo\n",
            "foo",
        ),
    ],
)
def test_load_models_file_rejects_unnamed_duplicate_and_colliding_models(
    tmp_path, content, expected_name
):
    path = tmp_path / "models.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=f"duplicate model name {expected_name!r}"):
        load_models_file(path)


def test_runtime_health_retains_preload_labels_for_same_package(
    qwen3_package, package_copy
):
    runtime = Runtime(
        ServeConfig(
            models=(
                ModelConfig(model=str(qwen3_package), device="cpu"),
                ModelConfig(model=str(package_copy), device="cpu"),
            )
        )
    )
    try:
        assert [served.label for served in runtime.served] == [
            qwen3_package.name,
            package_copy.name,
        ]
        # IDs are fixed from config before serving starts and do not change as models load.
        assert [served.served_id for served in runtime.served] == [
            qwen3_package.name,
            package_copy.name,
        ]
        assert [card["id"] for card in runtime.model_cards()] == [
            qwen3_package.name,
            package_copy.name,
        ]

        # Progressive loading: load the first model alone while the second copy is still
        # loading in the background. The advertised ID must not switch to the package ID.
        runtime.served[0].load()
        assert runtime.served[0].model is not None
        assert runtime.served[1].model is None
        assert [served.served_id for served in runtime.served] == [
            qwen3_package.name,
            package_copy.name,
        ]
        assert [card["id"] for card in runtime.model_cards()] == [
            qwen3_package.name,
            package_copy.name,
        ]
        client = TestClient(create_app(runtime))
        response = client.get("/v1/models")
        assert response.status_code == 200
        data = response.json()["data"]
        assert [item["id"] for item in data] == [
            qwen3_package.name,
            package_copy.name,
        ]
        assert runtime.lookup(data[0]["id"]) is runtime.served[0]

        # Now load the second copy: IDs and lookups must not mutate.
        runtime.served[1].load()
        assert runtime.served[1].model is not None
        assert [served.served_id for served in runtime.served] == [
            qwen3_package.name,
            package_copy.name,
        ]
        cards = runtime.model_cards()
        assert [card["id"] for card in cards] == [
            qwen3_package.name,
            package_copy.name,
        ]
        for card, served in zip(cards, runtime.served, strict=True):
            assert runtime.lookup(card["id"]) is served

        response = client.get("/v1/models")
        assert response.status_code == 200
        data = response.json()["data"]
        assert [item["id"] for item in data] == [
            qwen3_package.name,
            package_copy.name,
        ]
        for item, served in zip(data, runtime.served, strict=True):
            assert runtime.lookup(item["id"]) is served

        assert runtime.served[0].model is not None
        shared_package_id = runtime.served[0].model.info.id
        with pytest.raises(RuntimeServiceError) as exc_info:
            runtime.lookup(shared_package_id)
        assert exc_info.value.code == "model_not_found"
    finally:
        runtime.stop()


def test_runtime_preserves_distinct_unnamed_package_aliases(
    qwen3_package, qwen35_package
):
    runtime = Runtime(
        ServeConfig(
            models=(
                ModelConfig(model=str(qwen3_package), device="cpu"),
                ModelConfig(model=str(qwen35_package), device="cpu"),
            )
        )
    )
    runtime.start(background=False)
    try:
        assert [served.label for served in runtime.served] == [
            qwen3_package.name,
            qwen35_package.name,
        ]
        assert [served.served_id for served in runtime.served] == [
            qwen3_package.name,
            qwen35_package.name,
        ]

        cards = runtime.model_cards()
        assert [card["id"] for card in cards] == [
            qwen3_package.name,
            qwen35_package.name,
        ]

        assert runtime.served[0].model is not None
        assert runtime.served[1].model is not None
        qwen3_id = runtime.served[0].model.info.id
        qwen35_id = runtime.served[1].model.info.id
        assert qwen3_id != qwen35_id

        assert runtime.lookup(qwen3_id) is runtime.served[0]
        assert runtime.lookup(qwen35_id) is runtime.served[1]
        assert runtime.lookup(qwen3_package.name) is runtime.served[0]
        assert runtime.lookup(qwen35_package.name) is runtime.served[1]

        client = TestClient(create_app(runtime))
        response = client.get("/v1/models")
        assert response.status_code == 200
        data = response.json()["data"]
        assert [item["id"] for item in data] == [
            qwen3_package.name,
            qwen35_package.name,
        ]
        for item, served in zip(data, runtime.served, strict=True):
            assert runtime.lookup(item["id"]) is served
    finally:
        runtime.stop()


def test_runtime_lookup_prefers_advertised_id_over_alias(
    tmp_path, qwen3_package, qwen35_package
):
    colliding_package_b = tmp_path / "Decision-2.0-Tiny-Qwen3"
    shutil.copytree(qwen35_package, colliding_package_b)

    runtime = Runtime(
        ServeConfig(
            models=(
                ModelConfig(model=str(qwen3_package), device="cpu"),
                ModelConfig(model=str(colliding_package_b), device="cpu"),
            )
        )
    )
    runtime.start(background=False)
    try:
        assert runtime.served[0].model is not None
        assert runtime.served[1].model is not None
        assert runtime.served[0].model.info.id == colliding_package_b.name
        assert runtime.served[1].served_id == colliding_package_b.name

        cards = runtime.model_cards()
        assert [card["id"] for card in cards] == [
            qwen3_package.name,
            colliding_package_b.name,
        ]
        assert runtime.lookup(qwen3_package.name) is runtime.served[0]
        assert runtime.lookup(colliding_package_b.name) is runtime.served[1]
        assert runtime.lookup(runtime.served[1].model.info.id) is runtime.served[1]

        client = TestClient(create_app(runtime))
        response = client.get("/v1/models")
        assert response.status_code == 200
        data = response.json()["data"]
        assert [item["id"] for item in data] == [
            qwen3_package.name,
            colliding_package_b.name,
        ]
        for item, served in zip(data, runtime.served, strict=True):
            assert runtime.lookup(item["id"]) is served
    finally:
        runtime.stop()

"""The vLLM plugin in a real ``vllm serve``, on a tiny MOBIUS-1 package of random weights.

It needs a CUDA GPU and an environment where vLLM 0.36.0 and this package are installed. The reference is the runtime
on the CPU.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import importlib.util
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from safetensors.torch import load_file, save_file
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.runtime import Runtime
from vllm_srun.testing import mobius

INSTALLED = any(
    entry.value == "vllm_srun.vllm_plugin:register"
    for entry in importlib.metadata.entry_points(group="vllm.general_plugins")
)
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not INSTALLED or importlib.util.find_spec("vllm") is None,
        reason="needs vLLM with this package installed beside it",
    ),
]
SHARD = "model-00001-of-00001.safetensors"
NOUL = {"type": "noul", "instructions": "Is it?"}
TEMPERATURE = {"choice": {"2": 0.8, "3-4": 1.3}, "noul": 0.7, "score": 1.0}


@pytest.fixture(scope="module")
def package(tmp_path_factory) -> Path:
    # Heads of 32 dimensions, the fewest vLLM's Triton attention takes, and three full-attention layers: with the
    # writer's one, dropping the two-way mask changes no answer by more than 0.002.
    kinds = ["sliding_attention", "full_attention"] * 3
    layers = {
        "head_dim": 32,
        "num_hidden_layers": len(kinds),
        "layer_types": kinds,
        "layer_rope_theta": [500000.0 if "sliding" in kind else 0 for kind in kinds],
    }
    text_config = mobius.text_config
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mobius, "text_config", lambda vocab: text_config(vocab, **layers))
        # With a vision tower, as MOBIUS-1 has one, so that a text-only load is what runs.
        root = mobius.write_fixture(tmp_path_factory.mktemp("tiny"), vision=True)
    for name, change in (
        ("config.json", {"architectures": ["MuseGlimmerForConditionalGeneration"]}),
        ("decision_config.json", {"temperature": TEMPERATURE}),
        ("tokenizer_config.json", {"tokenizer_class": "PreTrainedTokenizerFast"}),
    ):
        path = root / name
        old = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps({**old, **change}))
    return root


def serve(package: Path, log: Path) -> tuple[subprocess.Popen, str]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    vllm = "-m vllm.entrypoints.cli.main"
    command = f"{sys.executable} {vllm} serve {package} --host 127.0.0.1 --port {port} --served-model-name tiny"
    limits = "--gpu-memory-utilization 0.05 --kv-cache-memory-bytes 256M --max-model-len 16384 --max-num-seqs 32"
    with open(log, "w") as out:
        server = subprocess.Popen(
            [*command.split(), *limits.split()],
            stdout=out,
            stderr=subprocess.STDOUT,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
    return server, f"http://127.0.0.1:{port}"


def wait(server: subprocess.Popen, url: str, log: Path) -> None:
    for _ in range(300):
        assert server.poll() is None, log.read_text()[-3000:]
        try:
            urllib.request.urlopen(f"{url}/health", timeout=2)
            return
        except OSError:
            time.sleep(1)
    raise TimeoutError(log.read_text()[-3000:])


@pytest.fixture(scope="module")
def post(package, tmp_path_factory):
    log = tmp_path_factory.mktemp("server") / "log"
    server, url = serve(package, log)

    def post(path, **body):
        request = urllib.request.Request(
            url + path,
            json.dumps({"model": "tiny", **body}).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode()

    try:
        wait(server, url, log)
        yield post
    finally:
        server.terminate()
        server.wait(60)


@pytest.fixture(scope="module")
def runtime(package):
    config = ModelConfig(model=str(package), device="cpu")
    runtime = Runtime(ServeConfig(models=(config,), offline=True))
    runtime.load()
    yield lambda body: asyncio.run(runtime.call("decisions", body))
    runtime.stop()


def probabilities(answer: dict) -> list[float]:
    if answer["type"] == "noul":
        return [1 - answer["noul"], answer["noul"]]
    return list(answer["probabilities"].values())


def requests() -> list[dict]:
    rng = random.Random(0)

    def text(words: int) -> str:
        letters = "abcdefghijklmnopqrstuvwxyz"
        return " ".join("".join(rng.choices(letters, k=5)) for _ in range(words))

    def asked(kind: int) -> dict:
        if kind == 0:
            return {"type": "noul", "instructions": text(4)}
        if kind == 1:
            levels = [text(2) for _ in range(rng.randint(2, 10))]
            return {"type": "score", "instructions": text(3), "criteria": levels}
        criteria = {f"{text(1)}{i}": text(2) for i in range(rng.choice([2, 4, 9]))}
        return {"type": "choice", "instructions": text(3), "criteria": criteria}

    # States shorter and longer than the window of 16 tokens, then more questions than vLLM is given at a time.
    sizes = [(1 + 21 * i, 1 + i % 5) for i in range(12)] + [(40, 129), (40, 300)]
    return [
        {
            "state": text(100)[:length],
            "questions": {f"q{i}": asked(i % 3 if n < 100 else 0) for i in range(n)},
        }
        for length, n in sizes
    ]


def test_the_answers_are_the_runtime_s(post, runtime):
    """A wrong mask or window moves these probabilities by 0.028 or more on average, BF16's rounding by 0.0045."""
    gaps = []
    for body in requests():
        status, got = post("/v1/systemone", **body)
        assert status == 200, got
        want_status, want = runtime(body)
        assert want_status == 200, want
        for name, answer in want["answers"].items():
            pairs = zip(
                probabilities(answer), probabilities(got["answers"][name]), strict=True
            )
            gaps += [abs(a - b) for a, b in pairs]
    assert len(gaps) > 800
    assert sum(gaps) / len(gaps) < 0.01 and max(gaps) < 0.08


def test_v1_decisions_reads_the_same_prompt(post):
    choices = [{"value": "a"}, {"value": "b", "description": "x"}]
    ask = {"type": "choice", "instructions": "Team?"}
    status, decisions = post(
        "/v1/decisions", input="Refund me", questions=[{**ask, "choices": choices}]
    )
    assert status == 200, decisions
    question = {**ask, "criteria": {"a": None, "b": "x"}}
    _, systemone = post("/v1/systemone", state="Refund me", questions={"q": question})
    got = [p["probability"] for p in decisions["answers"][0]["probabilities"]]
    assert got == pytest.approx(probabilities(systemone["answers"]["q"]), abs=0.02)
    tokens = [body["usage"]["input_tokens"] for body in (decisions, systemone)]
    assert tokens[0] == tokens[1]


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/systemone", {"state": "a <|eot|> b", "questions": {"q": NOUL}}),
        (
            "/v1/decisions",
            {
                "input": "a <|eot|> b",
                "questions": [{"type": "predicate", "instructions": "Is it?"}],
            },
        ),
    ],
)
def test_a_control_token_is_refused(post, path, body):
    status, text = post(path, **body)
    assert status == 400 and "control token" in text


def test_the_plugin_may_be_the_first_to_import_vllm():
    """vLLM's modules import one another, so in some orders the plugin would find half a module."""
    code = (
        "from vllm_srun import vllm_plugin; vllm_plugin.register()\n"
        "from vllm.entrypoints.openai.decisions import strategies\n"
        "assert {'MobiusForDecision', 'MobiusFlashForDecision'} <= {*strategies.READ_STRATEGIES}"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=300)


def test_a_package_that_lacks_a_tensor_does_not_start(package, tmp_path):
    """vLLM's own check passes over linear layers: without the plugin's, this loads as uninitialised memory."""
    root = shutil.copytree(package, tmp_path / "broken")
    name = "model.language_model.layers.1.mlp.down_proj.weight"
    tensors = load_file(root / SHARD)
    del tensors[name]
    save_file(tensors, root / SHARD, metadata={"format": "pt"})
    log = tmp_path / "log"
    server, _ = serve(root, log)
    try:
        assert server.wait(300) != 0
    finally:
        server.kill()
    assert f"not in its files: {name}" in log.read_text()

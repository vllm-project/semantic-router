"""The runtime refuses a ``tokenizers`` without the encoding API its families read, before any model loads."""

import sys
import types

import pytest
import tokenizers
import vllm_srun.runtime as runtime_module
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.errors import DependencyError
from vllm_srun.runtime import Runtime
from vllm_srun.text.tokenizer import check_tokenizers


def compiled_only(version: str) -> types.ModuleType:
    """A ``tokenizers`` shaped like 1.0: a Tokenizer that compiles instead of encoding, and encodings of IDs only."""
    module = types.ModuleType("tokenizers")
    module.__version__ = version
    module.Tokenizer = type("Tokenizer", (), {"compile": lambda self: None})
    module.Encoding = type("Encoding", (), {"ids": ()})
    return module


def test_the_installed_tokenizers_is_used_or_refused_by_name():
    # make model-runtime-fresh-check runs this with the newest tokenizers, past the declared bound.
    if hasattr(tokenizers.Tokenizer, "encode") and hasattr(
        tokenizers.Encoding, "offsets"
    ):
        check_tokenizers()
        return
    with pytest.raises(
        DependencyError, match=rf"tokenizers {tokenizers.__version__} .*'tokenizers<1'"
    ):
        check_tokenizers()


def test_a_tokenizers_without_offsets_is_refused(monkeypatch):
    monkeypatch.setitem(sys.modules, "tokenizers", compiled_only("1.0.0"))
    with pytest.raises(
        DependencyError,
        match=r"tokenizers 1\.0\.0 has no Tokenizer\.encode or Encoding\.offsets",
    ):
        check_tokenizers()


def test_a_model_fails_once_without_a_retry(monkeypatch, qwen3_package):
    checks = []

    def refuse():
        checks.append(None)
        raise DependencyError(
            "tokenizers 1.0.0 has no Tokenizer.encode or Encoding.offsets"
        )

    monkeypatch.setattr(runtime_module, "check_tokenizers", refuse)
    models = (ModelConfig(model=str(qwen3_package), name="dense", device="cpu"),)
    runtime = Runtime(ServeConfig(models=models, load_retry_seconds=0.01))
    runtime.start(background=True)
    try:
        runtime.wait(timeout=60)
        served = runtime.lookup("dense")
        assert served.health.state == "failed"
        assert served.health.reason.startswith("DependencyError: tokenizers 1.0.0")
        assert len(checks) == 1
    finally:
        runtime.stop()

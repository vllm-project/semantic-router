"""The TP loader reopens only the files whose headers the planner saw."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import safetensors
import torch
from vllm_srun.engines.native.parallel.index import TensorInfo, inspect_headers
from vllm_srun.registry.artifacts import sha256_file
from vllm_srun.testing.fixtures import save


def _write(path, tensor):
    save({"weight": tensor}, path)
    return path, sha256_file(path)


def test_index_identifies_content_across_roots_and_disambiguates_keys(tmp_path):
    weights = torch.arange(12, dtype=torch.float16).reshape(3, 4)
    factors = torch.ones((4, 1), dtype=torch.bfloat16)
    left = {
        "model": _write(tmp_path / "left" / "model", weights),
        "adapter/a": _write(tmp_path / "left" / "branch", factors),
    }
    right = {
        "adapter/a": _write(tmp_path / "right" / "branch", factors),
        "model": _write(tmp_path / "right" / "model", weights),
    }
    index = inspect_headers(left)
    assert index.digest == inspect_headers(right).digest
    assert index.digest != inspect_headers({"model": right["model"]}).digest
    assert index.tensors == (
        TensorInfo("adapter/a", "weight", (4, 1), torch.bfloat16),
        TensorInfo("model", "weight", (3, 4), torch.float16),
    )
    with index.open("model") as reader:
        assert torch.equal(reader.get_slice("weight")[:, 1:3], weights[:, 1:3])
    with pytest.raises(ValueError, match="unindexed"), index.open("other"):
        pytest.fail("opened an unindexed file")


def test_index_reads_metadata_without_materializing_weights(tmp_path, monkeypatch):
    source = _write(tmp_path / "weights", torch.ones((2, 3)))
    original = safetensors.safe_open

    @contextmanager
    def headers_only(*args, **kwargs):
        with original(*args, **kwargs) as reader:

            def metadata(key):
                view = reader.get_slice(key)
                return SimpleNamespace(
                    get_dtype=view.get_dtype, get_shape=view.get_shape
                )

            yield SimpleNamespace(keys=reader.keys, get_slice=metadata)

    monkeypatch.setattr(safetensors, "safe_open", headers_only)
    index = inspect_headers({"model": source})
    assert index.tensors == (TensorInfo("model", "weight", (2, 3), torch.float32),)


def test_index_rejects_bad_snapshot_before_loading(tmp_path):
    path, digest = _write(tmp_path / "weights", torch.ones(1))
    with pytest.raises(ValueError, match="empty"):
        inspect_headers({})
    with pytest.raises(ValueError, match="unsafe"):
        inspect_headers({"../other": (path, digest)})
    with pytest.raises(ValueError, match="digest mismatch"):
        inspect_headers({"model": (path, "0" * 64)})
    with pytest.raises(ValueError, match="unsupported checkpoint dtype"):
        inspect_headers({"model": _write(tmp_path / "packed", torch.arange(4))})


@pytest.mark.parametrize("during_read", [False, True])
def test_index_rejects_replacement_with_identical_header(tmp_path, during_read):
    path, digest = _write(tmp_path / "weights", torch.ones((3, 2)))
    index = inspect_headers({"model": (path, digest)})
    replacement, _ = _write(tmp_path / "other", torch.zeros((3, 2)))
    if not during_read:
        replacement.replace(path)
    with pytest.raises(ValueError, match="file changed"), index.open("model") as reader:
        assert during_read
        assert reader.get_slice("weight")[0:1, :].shape == (1, 2)
        replacement.replace(path)

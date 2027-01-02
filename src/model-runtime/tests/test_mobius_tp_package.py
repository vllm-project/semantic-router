"""The release and the tensors selected for text execution have distinct identities."""

from dataclasses import replace

import pytest
import torch
from safetensors.torch import load_file
from vllm_srun.errors import PackageError
from vllm_srun.families.mobius import tp_steps, tp_weights
from vllm_srun.families.mobius.family import MobiusFamily
from vllm_srun.plugins.base import PackageRef
from vllm_srun.registry.artifacts import safetensors_elements
from vllm_srun.testing.mobius import write_extensions, write_fixture

TEXT = ("extract", "span", "verify", "relation")
CPU = torch.device("cpu")


@pytest.fixture
def verified(tmp_path):
    root = write_fixture(tmp_path, vision=True)
    write_extensions(root, kinds=(*TEXT, "box", "track"), fork=2)
    return MobiusFamily().verify(PackageRef(root))


def test_select_only_text_from_verified_release(verified):
    root = verified.ref.root
    package = tp_weights.describe(verified)
    package.validate()
    assert package.model_sha256 == verified.model_sha256
    assert set(package.files) == {
        "model-00001-of-00001.safetensors",
        "readout.safetensors",
        *(f"extensions/{kind}/adapter.safetensors" for kind in TEXT),
        *(f"extensions/{kind}/heads.safetensors" for kind in TEXT),
    }
    assert len(package.heads) == 21
    assert len(package.adapters) == 4
    for adapter in package.adapters:
        assert len(adapter.targets) == 8 * package.config["num_hidden_layers"]
        assert set(load_file(str(root / adapter.file))) == {
            key for target in adapter.targets for key in adapter.keys(target)
        }
    parameters = sum(
        safetensors_elements(root / name) for name in set(package.backbone.values())
    )
    assert package.parameters == parameters + 255 * package.config["hidden_size"]
    total = package.parameters + safetensors_elements(root / "vision/model.safetensors")
    pinned = replace(verified, loaded_parameters=total)
    assert tp_weights.describe(pinned).digest == package.digest
    with pytest.raises(PackageError, match="parameter count"):
        tp_weights.describe(replace(verified, loaded_parameters=total + 1))
    with pytest.raises(PackageError, match="pinned digest"):
        tp_weights.read(root)


def test_output_rank_uses_assigned_storage_and_checks_core(verified):
    package = tp_weights.describe(verified)
    files = {
        file: load_file(str(verified.ref.root / file))
        for file in {head.file for head in package.heads}
    }
    targets = {h.name: files[h.file][h.key] for h in package.heads}
    bound = package.bind_heads(targets, CPU)
    assert bound.readout is targets["heads.readout"]
    assert set(bound.extensions) == set(TEXT)
    assert bound.extensions["span"].fork_from == 2
    assert bound.extensions["verify"].heads.temperature == 0.87
    for kind, extension in bound.extensions.items():
        name = f"heads.{kind}"
        assert extension.heads.readout is targets[f"{name}.readout.weight"]
        for attr in ("U", "V", "s", "b"):
            assert getattr(extension.heads, attr) is targets[f"{name}.pointer.{attr}"]
    with pytest.raises(PackageError, match="target set"):
        package.bind_heads({**targets, "other": torch.empty(1)}, CPU)
    with pytest.raises(PackageError, match="incompatible"):
        package.bind_heads({**targets, "heads.readout": bound.readout.bfloat16()}, CPU)
    bound.readout.zero_()
    with pytest.raises(PackageError, match="FINGERPRINT"):
        package.bind_heads(targets, CPU)


def test_same_shape_head_swap_changes_identity(verified):
    package = tp_weights.describe(verified)
    heads = {h.name: h for h in package.heads}
    left = heads["heads.extract.readout.weight"]
    right = heads["heads.verify.readout.weight"]
    assert left.shape == right.shape and left.key == right.key
    heads[left.name] = replace(left, file=right.file)
    heads[right.name] = replace(right, file=left.file)
    with pytest.raises(PackageError, match="bindings changed"):
        replace(package, heads=tuple(heads.values())).validate()


def test_requires_the_complete_text_extensions(tmp_path):
    root = write_extensions(write_fixture(tmp_path), kinds=TEXT[:-1])
    with pytest.raises(PackageError, match="missing MOBIUS-1 text extension"):
        tp_weights.describe(MobiusFamily().verify(PackageRef(root)))


def test_metadata_cannot_change_after_verification(verified):
    path = verified.ref.root / "FINGERPRINT.json"
    path.write_text("{}")
    with pytest.raises(PackageError, match="metadata changed"):
        tp_weights.describe(verified)


def test_frontend_rechecks_tokenizer_after_weight_planning(verified):
    package = tp_weights.describe(verified)
    # Still valid JSON with exactly the same code IDs, but a different file.
    with (verified.ref.root / "tokenizer.json").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(PackageError, match="metadata changed"):
        tp_steps.frontend(verified, package, 64)

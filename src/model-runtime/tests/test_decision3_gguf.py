from copy import deepcopy
from dataclasses import replace
from shutil import copytree
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from vllm_srun.errors import PackageError
from vllm_srun.families.decision3 import gguf
from vllm_srun.families.decision3.family import Decision3Family
from vllm_srun.plugins.base import PackageRef, RegistryOptions
from vllm_srun.plugins.decisions import compare_answers
from vllm_srun.registry.artifacts import sha256_file
from vllm_srun.supervision.readiness import golden_check


@pytest.fixture
def package(tmp_path, d3_text_package, monkeypatch):
    root = copytree(d3_text_package, tmp_path / "source")
    source = replace(
        gguf.builtin.lookup("vllm-sr/d3-nano"),
        manifest_sha256=sha256_file(root / gguf.pkg.MANIFEST_NAME),
    )
    monkeypatch.setattr(
        gguf.builtin, "lookup", lambda repo: source if repo == source.repo_id else None
    )
    weight = tmp_path / gguf.WEIGHT
    weight.write_bytes(b"GGUF")
    monkeypatch.setitem(gguf.DIGESTS, gguf.WEIGHT, sha256_file(weight))
    return Decision3Family(RegistryOptions(base_path=str(root))), PackageRef(tmp_path)


def test_gguf_spec(package, d3_text_package):
    family, ref = package
    assert family.detect(ref)
    spec = family.describe(family.verify(ref))
    assert spec.backbone.model_type == "qwen3_5_text_gguf"
    assert spec.backbone.weight_files == (ref.root / gguf.WEIGHT,)
    assert spec.backbone.config["attention_mode"] == gguf.pkg.NONCAUSAL
    native = family.verify(PackageRef(d3_text_package))
    assert spec.max_input_tokens == native.max_input_tokens
    assert not spec.towers


@pytest.mark.parametrize(
    "name", [gguf.WEIGHT, "source/readout.safetensors", "source/decision_config.json"]
)
def test_gguf_rejects_changed_files(package, name):
    family, ref = package
    (ref.root / name).write_bytes(b"changed")
    with pytest.raises(PackageError, match=name.split("/")[-1]):
        family.verify(ref)


def test_gguf_rejects_causal_attention(package, monkeypatch):
    family, ref = package
    check = gguf.pkg.check_decision_config

    def causal(config):
        return {**check(config), "attention_mode": "causal"}

    monkeypatch.setattr(gguf.pkg, "check_decision_config", causal)
    with pytest.raises(PackageError, match="matching noncausal backbone"):
        family.verify(ref)


def test_gguf_rejects_wrong_codes(package, monkeypatch):
    family, ref = package
    check = gguf.pkg.check_decision_config

    def swapped(config):
        result = check(config)
        result["token_ids"].reverse()
        return result

    monkeypatch.setattr(gguf.pkg, "check_decision_config", swapped)
    with pytest.raises(PackageError, match="answer codes"):
        family.verify(ref)


def test_gguf_requires_pinned_revision(tmp_path):
    with pytest.raises(PackageError, match=gguf.REVISION):
        Decision3Family(RegistryOptions()).fetch(
            PackageRef(tmp_path, gguf.REPO, "main")
        )


@pytest.mark.parametrize("fmt", ["BF16", "Q4_K_M"])
def test_explicit_format(package, monkeypatch, fmt):
    family, ref = package
    name = f"d3-nano-{fmt}.gguf"
    weight = ref.root / name
    weight.write_bytes(fmt.encode())
    monkeypatch.setitem(gguf.DIGESTS, name, sha256_file(weight))
    with pytest.raises(PackageError, match="gguf_format"):
        family.verify(ref)
    selected = Decision3Family(
        replace(family.options, model_options={"gguf_format": fmt})
    )
    spec = selected.describe(selected.verify(ref))
    assert spec.backbone.weight_files == (weight,)
    assert spec.name == weight.stem


def test_unknown_gguf_format(package):
    family, ref = package
    with pytest.raises(PackageError, match="gguf_format"):
        gguf.weight_name(
            ref, replace(family.options, model_options={"gguf_format": "auto"})
        )


def test_gguf_readout_skips_source_weights(package):
    family, ref = package
    (ref.root / "source/readout.safetensors").unlink()
    selected = Decision3Family(
        replace(family.options, model_options={"gguf_readout": True})
    )
    verified = selected.verify(ref)
    assert "readout.safetensors" not in verified.manifest["files_sha256"]


def test_gguf_readout_uses_output_type_and_code_order(tmp_path, monkeypatch):
    tensor = SimpleNamespace(
        name="output.weight",
        shape=[2, 256, 1, 1],
        data=np.arange(512, dtype=np.float32).reshape(256, 2),
        tensor_type="Q6_K",
    )
    dequantize = Mock(side_effect=lambda data, kind: data)
    reader = SimpleNamespace(tensors=[tensor])
    monkeypatch.setattr(
        gguf,
        "import_module",
        lambda name: SimpleNamespace(
            GGUFReader=lambda path: reader, dequantize=dequantize
        ),
    )
    ids = list(range(255, 0, -1))
    rows = gguf.readout(tmp_path, ids, 256, 2)
    assert rows.tolist() == tensor.data[ids].tolist()
    assert dequantize.call_args.args[1] == "Q6_K"
    with pytest.raises(PackageError, match=r"output\.weight"):
        gguf.readout(tmp_path, ids, 256, 3)


@pytest.mark.parametrize("bad", [-1, 1, 256])
def test_gguf_readout_checks_code_ids(tmp_path, bad):
    with pytest.raises(PackageError, match="token IDs"):
        gguf.readout(tmp_path, [bad, *range(1, 255)], 256, 2)


@pytest.mark.parametrize(
    "device,key", [("cpu", "cpu:arm64:default:bf16_emulated"), ("mps", "mps:arm64")]
)
def test_gguf_golden_by_identity_and_device(package, device, key):
    family, ref = package
    verified = family.verify(ref)
    identity = "69f7253982db0eeb59b142b115254f0cc9ead57c3e57b5edbd4555365c1ada3f"
    requests = family.golden(replace(verified, model_sha256=identity))
    values = deepcopy(requests[0]["expected"][key])

    def check(reference):
        return golden_check(
            lambda surface, body: values,
            lambda surface, answers, expected, tolerance: compare_answers(
                answers, expected, tolerance
            ),
            requests,
            device,
            reference,
        ).status

    assert check(key) == "matched"
    assert check("unknown") == "unverified"
    assert not gguf.golden(identity, "d3-nano-BF16.gguf")
    assert not gguf.golden("unknown", gguf.WEIGHT)
    values["reasoning"]["noul"] = 0.9
    assert check(key) == "failed"


def test_gguf_vision_requires_pinned_projector(package):
    family, ref = package
    selected = Decision3Family(
        replace(family.options, model_options={"gguf_vision": True})
    )
    with pytest.raises(PackageError, match=gguf.PROJECTOR):
        selected.verify(ref)
    (ref.root / gguf.PROJECTOR).write_bytes(b"invalid")
    with pytest.raises(PackageError, match="projector"):
        selected.verify(ref)
    assert not family.describe(family.verify(ref)).towers


def test_image_record_requires_projector_identity():
    plain = "69f7253982db0eeb59b142b115254f0cc9ead57c3e57b5edbd4555365c1ada3f"
    vision = "37da4d94c102f3bb6cb23fd294120e72f0208a341a39db34620684e443f81b39"
    assert not gguf.golden(plain, gguf.WEIGHT, images=True)
    answers = gguf.golden(vision, gguf.WEIGHT, images=True)
    assert answers["mps:arm64"]["image_colour"]["choice"] == "other"

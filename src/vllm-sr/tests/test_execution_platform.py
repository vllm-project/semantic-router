"""Platform discovery, visible-device mapping and target isolation."""

import json

import pytest
from cli import execution_platform as platform
from cli.config_translator import _apply_gateway_and_platform

read_cluster_devices = platform._cluster_devices
read_host_devices = platform._host_devices


def kfd_host(monkeypatch, tmp_path, *versions):
    """A local host whose KFD topology lists a CPU node, then one GPU node per version."""
    nodes = tmp_path / "nodes"
    for index, version in enumerate((0, *versions)):
        node = nodes / str(index)
        node.mkdir(parents=True)
        (node / "properties").write_text(
            f"cpu_cores_count {16 if not version else 0}\n"
            f"gfx_target_version {version}\n"
        )
    device = tmp_path / "kfd"
    device.touch()
    monkeypatch.setattr(platform, "KFD_DEVICE", device)
    monkeypatch.setattr(platform, "KFD_TOPOLOGY_NODES", nodes)
    monkeypatch.setattr(platform, "_local_container_host", lambda: True)
    monkeypatch.setattr(platform.shutil, "which", lambda _name: None)
    monkeypatch.setattr(platform, "_host_devices", read_host_devices)


def test_auto_leaves_an_amd_gpu_the_rocm_image_does_not_serve_on_cpu(
    monkeypatch, tmp_path
):
    # A Ryzen 7040 laptop's Radeon 780M (gfx1103) has /dev/kfd, but the ROCm
    # image carries no code for it, so a first serve must not pull that image.
    kfd_host(monkeypatch, tmp_path, 110003)
    assert platform._amd_gpu_archs() == ["gfx1103"]
    assert platform.resolve_execution_platform("auto") == "cpu"


@pytest.mark.parametrize(
    "version,arch",
    [(90010, "gfx90a"), (90402, "gfx942"), (90500, "gfx950"), (110501, "gfx1151")],
)
def test_auto_selects_rocm_for_each_gpu_the_image_serves(
    monkeypatch, tmp_path, version, arch
):
    kfd_host(monkeypatch, tmp_path, version)
    assert platform._amd_gpu_archs() == [arch]
    assert platform.resolve_execution_platform("auto") == "rocm"


def test_rocm_device_ids_keep_rocm_order_and_skip_unserved_gpus(monkeypatch, tmp_path):
    kfd_host(monkeypatch, tmp_path, 110003, 90402, 90402)
    assert platform.placement_devices("rocm") == (1, 2)


@pytest.mark.parametrize("value", ["cpu", "cuda", "rocm"])
def test_explicit_platform_does_not_probe_an_unrelated_host(monkeypatch, value):
    monkeypatch.setattr(
        platform, "_host_devices", lambda: pytest.fail("unexpected discovery")
    )
    assert platform.resolve_execution_platform(value, target="kubernetes") == value


@pytest.mark.parametrize("value", ["amd", "nvidia", "CUDA", "unknown"])
def test_platform_names_have_no_vendor_aliases(value):
    with pytest.raises(ValueError, match="auto, cpu, cuda or rocm"):
        platform.resolve_execution_platform(value)


def test_auto_uses_target_cluster_not_control_host(monkeypatch):
    monkeypatch.setattr(
        platform, "_host_devices", lambda: pytest.fail("control host inspected")
    )
    contexts = []
    monkeypatch.setattr(
        platform,
        "_cluster_devices",
        lambda context, **kwargs: contexts.append(context)
        or {"rocm": (0, 1), "cuda": ()},
    )
    assert (
        platform.resolve_execution_platform(
            "auto", target="kubernetes", context="my-cluster"
        )
        == "rocm"
    )
    assert contexts == ["my-cluster"]


def test_auto_requires_disambiguation_for_mixed_accelerators(monkeypatch):
    monkeypatch.setattr(platform, "_host_devices", lambda: {"rocm": (0,), "cuda": (0,)})
    with pytest.raises(ValueError, match="Both CUDA and ROCm"):
        platform.resolve_execution_platform("auto")


def test_auto_honors_visibility_before_selecting_backend(monkeypatch):
    monkeypatch.setattr(platform, "_host_devices", lambda: {"rocm": (0,), "cuda": (0,)})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert platform.resolve_execution_platform("auto") == "rocm"


@pytest.mark.parametrize(
    "name,value,backend",
    [
        ("VLLM_SR_AMD_ROUTER_VISIBLE_DEVICES", "GPU-1f2e3d4c5b6a7980", "rocm"),
        ("ROCR_VISIBLE_DEVICES", "GPU-1f2e3d4c5b6a7980,GPU-0e5a1b7f61c0d2e9", "rocm"),
        ("CUDA_VISIBLE_DEVICES", "GPU-5b1c4c2e-8f1d-4d38-9a0e-3f9b6c1d2e7a", "cuda"),
    ],
)
def test_auto_selects_the_backend_a_uuid_mask_names(monkeypatch, name, value, backend):
    monkeypatch.setattr(
        platform, "_host_devices", lambda: {"rocm": (), "cuda": (), backend: (0, 1)}
    )
    monkeypatch.setenv(name, value)
    assert platform.resolve_execution_platform("auto") == backend
    with pytest.raises(ValueError, match="numeric host indices with --device-ids"):
        platform.placement_devices(backend)


def test_physical_gpu_ids_map_through_effective_rocm_mask(monkeypatch):
    monkeypatch.setenv("VLLM_SR_AMD_ROUTER_VISIBLE_DEVICES", "7,3")
    monkeypatch.setenv(
        "ROCR_VISIBLE_DEVICES", "1"
    )  # Container isolation overrides this.
    visible = platform.visible_device_ids("rocm", tuple(range(8)))
    assert visible == (7, 3)
    assert platform.device_ordinals((3, 7), "rocm", visible) == (1, 0)
    assert platform.runtime_gpu_environment("rocm") == {"ROCR_VISIBLE_DEVICES": "7,3"}
    with pytest.raises(ValueError, match="outside"):
        platform.device_ordinals((0,), "rocm", visible)


def test_unmasked_ids_remain_physical_ordinals():
    assert platform.device_ordinals((7, 3), "rocm", tuple(range(8))) == (7, 3)


def test_cuda_mask_is_forwarded_and_validated(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,2")
    assert platform.visible_device_ids("cuda", tuple(range(6))) == (5, 2)
    assert platform.device_ordinals((2,), "cuda", (5, 2)) == (1,)
    assert platform.runtime_gpu_environment("cuda") == {"CUDA_VISIBLE_DEVICES": "5,2"}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "9")
    with pytest.raises(ValueError, match="unavailable"):
        platform.visible_device_ids("cuda", tuple(range(6)))


def test_cluster_discovery_uses_ready_schedulable_nodes(monkeypatch):
    def node(count, *, ready=True, unschedulable=False):
        return {
            "spec": {"unschedulable": unschedulable},
            "status": {
                "allocatable": {"amd.com/gpu": str(count)},
                "conditions": [
                    {"type": "Ready", "status": "True" if ready else "False"}
                ],
            },
        }

    commands = []
    monkeypatch.setattr(
        platform,
        "_output",
        lambda args: commands.append(args)
        or json.dumps(
            {"items": [node(8, ready=False), node(4, unschedulable=True), node(2)]}
        ),
    )
    assert read_cluster_devices("chosen") == {"cuda": (), "rocm": (0, 1)}
    assert commands == [
        ["kubectl", "--context", "chosen", "get", "nodes", "-o", "json"]
    ]


@pytest.mark.parametrize(
    "taints,tolerations,expected",
    [
        ([], [], "cuda"),
        ([{"effect": "NoSchedule"}], [], "cpu"),
        ([{"effect": "NoExecute"}], [], "cpu"),
        ([{"effect": "PreferNoSchedule"}], [], "cuda"),
        ([{}], [{"key": "dedicated", "value": "training"}], "cuda"),
        ([{}], [{"key": "dedicated", "value": "training", "operator": ""}], "cuda"),
        (
            [{}],
            [
                {
                    "key": "dedicated",
                    "value": "training",
                    "operator": "Equal",
                    "effect": "NoSchedule",
                }
            ],
            "cuda",
        ),
        ([{}], [{"key": "dedicated", "value": "other"}], "cpu"),
        ([{}], [{"key": "other", "value": "training"}], "cpu"),
        ([{}], [{"key": "dedicated", "operator": "Exists"}], "cuda"),
        ([{}], [{"key": "other", "operator": "Exists"}], "cpu"),
        ([{}], [{"operator": "Exists"}], "cuda"),
        ([{}], [{"operator": "Exists", "effect": "NoExecute"}], "cpu"),
        ([{}], [{"operator": "Exists", "effect": "NoSchedule"}], "cuda"),
        (
            [{}, {"key": "reserved", "effect": "NoExecute"}],
            [{"key": "dedicated", "operator": "Exists"}],
            "cpu",
        ),
        (
            [{}, {"key": "reserved", "effect": "NoExecute"}],
            [
                {"key": "dedicated", "operator": "Exists"},
                {"key": "reserved", "operator": "Exists", "effect": "NoExecute"},
            ],
            "cuda",
        ),
    ],
)
def test_auto_respects_all_hard_taints(monkeypatch, taints, tolerations, expected):
    monkeypatch.setattr(platform, "_cluster_devices", read_cluster_devices)
    node = {
        "spec": {
            "taints": [
                {"key": "dedicated", "value": "training", "effect": "NoSchedule", **t}
                for t in taints
            ]
        },
        "status": {
            "allocatable": {"nvidia.com/gpu": "1"},
            "conditions": [{"type": "Ready", "status": "True"}],
        },
    }
    monkeypatch.setattr(platform, "_output", lambda _: json.dumps({"items": [node]}))
    assert (
        platform.resolve_execution_platform(
            "auto", target="kubernetes", tolerations_provider=lambda: tolerations
        )
        == expected
    )


@pytest.mark.parametrize("value", ["cpu", "cuda", "rocm"])
def test_explicit_platform_does_not_load_tolerations(value):
    def unexpected():
        pytest.fail("explicit platforms must bypass discovery")

    assert (
        platform.resolve_execution_platform(
            value, target="kubernetes", tolerations_provider=unexpected
        )
        == value
    )


@pytest.mark.parametrize(
    "devices,count",
    [
        (["rocm:0"] * 4, 1),
        (["rocm:0", "rocm:3"], 4),
        (["rocm:0,rocm:1"], 2),
        (["rocm:2,rocm:3", "rocm:0,rocm:1"], 4),
    ],
)
def test_kubernetes_allocates_devices_not_process_count(devices, count):
    document = {
        "global": {
            "model_catalog": {
                "deployments": {
                    "primary": {
                        "provider": "model_runtime",
                        "artifact": "acme/model",
                        "replicas": [{"device": value} for value in devices],
                    }
                }
            }
        }
    }
    values = {}
    _apply_gateway_and_platform(
        values,
        gateway="standalone",
        platform="rocm",
        image_overridden=False,
        config=document,
    )
    assert values["resources"]["limits"]["amd.com/gpu"] == count
    assert values["resources"]["requests"]["amd.com/gpu"] == count
    assert "rocm" in values["image"]["repository"]


def test_explicit_placement_keeps_raw_inventory(monkeypatch):
    """Filtering auto selection must not change explicit placement discovery."""
    monkeypatch.setattr(platform, "_cluster_devices", read_cluster_devices)
    monkeypatch.setattr(
        platform,
        "_output",
        lambda _: json.dumps(
            {
                "items": [
                    {
                        "spec": {
                            "taints": [{"key": "dedicated", "effect": "NoSchedule"}]
                        },
                        "status": {
                            "allocatable": {"nvidia.com/gpu": "1"},
                            "conditions": [{"type": "Ready", "status": "True"}],
                        },
                    }
                ]
            }
        ),
    )
    assert platform.placement_devices("cuda", target="kubernetes") == (0,)
    assert platform.resolve_execution_platform("auto", target="kubernetes") == "cpu"

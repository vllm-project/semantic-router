"""Resolve an execution backend on the deployment target, before config mutation."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from cli.container_gpu_isolation import AMD_ROUTER_VISIBLE_DEVICES_ENV
from cli.container_runtime import get_container_runtime
from cli.utils import get_logger

log = get_logger(__name__)

PLATFORMS = ("auto", "cpu", "cuda", "rocm")
KFD_DEVICE = Path("/dev/kfd")
KFD_TOPOLOGY_NODES = Path("/sys/class/kfd/kfd/topology/nodes")
# The GPUs the vllm-sr-rocm image carries code for: ROCM_GPU_ARCHS in
# tools/docker/Dockerfile.extproc, which a test keeps equal to this list.
ROCM_IMAGE_GPU_ARCHS = ("gfx90a", "gfx942", "gfx950", "gfx1151")
GPU_RESOURCES = {"cuda": "nvidia.com/gpu", "rocm": "amd.com/gpu"}


def _output(command):
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=15, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(
            f"Cannot inspect execution target with {command[0]}"
        ) from error
    if result.returncode:
        raise ValueError(
            f"Cannot inspect execution target with {command[0]}; choose an explicit platform or check target access"
        )
    return result.stdout


def _tolerates(taint, toleration):
    """Match one configured toleration as Kubernetes does for scheduling."""
    if toleration.get("effect") and toleration["effect"] != taint.get("effect"):
        return False
    if toleration.get("key") and toleration["key"] != taint.get("key"):
        return False
    operator = toleration.get("operator") or "Equal"
    return operator == "Exists" or (
        operator == "Equal"
        and toleration.get("key") == taint.get("key")
        and (toleration.get("value") or "") == taint.get("value", "")
    )


def _cluster_devices(context=None, *, tolerations=None):
    """Inventory usable GPU pools, without attempting full scheduler simulation."""
    command = ["kubectl"]
    if context:
        command += ["--context", context]
    nodes = json.loads(_output([*command, "get", "nodes", "-o", "json"]))
    counts = dict.fromkeys(GPU_RESOURCES, 0)
    for node in nodes.get("items", []):
        if node.get("spec", {}).get("unschedulable"):
            continue
        if tolerations is not None and any(
            taint.get("effect") in ("NoSchedule", "NoExecute")
            and not any(_tolerates(taint, item) for item in tolerations)
            for taint in node.get("spec", {}).get("taints", [])
        ):
            continue
        status = node.get("status", {})
        if not any(
            item.get("type") == "Ready" and item.get("status") == "True"
            for item in status.get("conditions", [])
        ):
            continue
        for platform, resource in GPU_RESOURCES.items():
            counts[platform] = max(
                counts[platform], int(status.get("allocatable", {}).get(resource, 0))
            )
    return {platform: tuple(range(count)) for platform, count in counts.items()}


def _local_container_host():
    if sys.platform != "linux":
        return False
    runtime = get_container_runtime()
    endpoint = (
        os.getenv("DOCKER_HOST", "")
        if runtime == "docker"
        else os.getenv("CONTAINER_HOST", "")
    )
    if runtime == "docker" and not endpoint:
        endpoint = json.loads(
            _output(
                [
                    runtime,
                    "context",
                    "inspect",
                    "--format",
                    "{{json .Endpoints.docker.Host}}",
                ]
            )
        )
    if endpoint and not endpoint.startswith("unix://"):
        raise ValueError(
            "Automatic device discovery requires a local container host; select an explicit platform for a remote daemon"
        )
    info = json.loads(_output([runtime, "info", "--format", "{{json .}}"]))
    # Docker Desktop/Podman machines run a VM. Host GPU nodes are not its hardware.
    system = str(info.get("OperatingSystem", ""))
    return "docker desktop" not in system.lower()


def _host_devices():
    devices = {"cuda": (), "rocm": ()}
    if not _local_container_host():
        return devices
    if shutil.which("nvidia-smi"):
        try:
            result = _output(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"]
            )
            devices["cuda"] = tuple(
                int(line.strip()) for line in result.splitlines() if line.strip()
            )
        except ValueError:
            pass
    if KFD_DEVICE.exists():
        archs = _amd_gpu_archs()
        devices["rocm"] = tuple(
            index for index, arch in enumerate(archs) if arch in ROCM_IMAGE_GPU_ARCHS
        )
        unserved = sorted(set(archs) - set(ROCM_IMAGE_GPU_ARCHS))
        if unserved:
            log.info(
                f"AMD GPU {', '.join(unserved)} is not one the ROCm image serves "
                f"({', '.join(ROCM_IMAGE_GPU_ARCHS)}); automatic detection leaves it out"
            )
    return devices


def _amd_gpu_archs():
    """The gfx target of each AMD GPU in ROCm device order: the KFD topology's GPU nodes."""
    nodes = sorted(
        (node for node in KFD_TOPOLOGY_NODES.glob("*") if node.name.isdecimal()),
        key=lambda node: int(node.name),
    )
    archs = []
    for node in nodes:
        found = re.search(
            r"^gfx_target_version (\d+)$", (node / "properties").read_text(), re.M
        )
        version = int(found.group(1)) if found else 0
        if version:  # CPU nodes report 0
            major, minor, stepping = (
                version // 10000,
                version // 100 % 100,
                version % 100,
            )
            archs.append(f"gfx{major}{minor:x}{stepping:x}")
    return archs


def visible_device_ids(platform, available):
    """Host IDs in runtime-visible order; refuse UUID masks instead of guessing."""
    masks = list(runtime_gpu_environment(platform).items())
    if len(masks) > 1:
        raise ValueError(
            "Set only one ROCm visibility mask so host device indices are unambiguous"
        )
    if not masks:
        return tuple(available)
    name, value = masks[0]
    if value in ("", "-1"):
        return ()
    pieces = value.split(",")
    if any(not part.isdecimal() for part in pieces):
        raise ValueError(f"{name} must use numeric host indices with --device-ids")
    ids = tuple(int(part) for part in pieces)
    if len(set(ids)) != len(ids) or not set(ids).issubset(available):
        raise ValueError(f"{name} names duplicate or unavailable GPU indices")
    return ids


def _any_visible(platform, available):
    """Whether a visibility mask leaves a GPU visible; a UUID mask names GPUs without their host IDs."""
    masks = list(runtime_gpu_environment(platform).values())
    if (
        len(masks) == 1
        and masks[0] not in ("", "-1")
        and not all(part.isdecimal() for part in masks[0].split(","))
    ):
        return True
    return bool(visible_device_ids(platform, available))


def resolve_execution_platform(
    platform=None, *, target="docker", context=None, tolerations_provider=None
):
    requested = (
        platform
        if platform is not None
        else os.getenv("VLLM_SR_PLATFORM", os.getenv("DASHBOARD_PLATFORM", "auto"))
    )
    if requested not in PLATFORMS:
        raise ValueError("--platform must be auto, cpu, cuda or rocm")
    if requested != "auto":
        if target == "docker" and sys.platform != "linux" and requested != "cpu":
            raise ValueError("GPU container platforms require a Linux execution host")
        return requested
    inventory = (
        _cluster_devices(
            context,
            tolerations=tolerations_provider() if tolerations_provider else (),
        )
        if target == "kubernetes"
        else _host_devices()
    )
    candidates = [
        name
        for name, ids in inventory.items()
        if ids and (target == "kubernetes" or _any_visible(name, ids))
    ]
    if len(candidates) > 1:
        raise ValueError(
            "Both CUDA and ROCm are available; choose --platform explicitly"
        )
    return candidates[0] if candidates else "cpu"


def placement_devices(platform, *, target="docker", context=None):
    if platform == "cpu":
        return ()
    inventory = _cluster_devices(context) if target == "kubernetes" else _host_devices()
    ids = inventory[platform]
    return ids if target == "kubernetes" else visible_device_ids(platform, ids)


def device_ordinals(ids, platform, available):
    if not set(ids).issubset(available):
        raise ValueError(
            "--device-ids selects a GPU outside the available execution devices"
        )
    masked = bool(runtime_gpu_environment(platform))
    return tuple(available.index(value) if masked else value for value in ids)


def runtime_gpu_environment(platform):
    if platform == "rocm" and os.getenv(AMD_ROUTER_VISIBLE_DEVICES_ENV, "").strip():
        if "HIP_VISIBLE_DEVICES" in os.environ:
            raise ValueError("Use only one ROCm visibility mask")
        return {
            "ROCR_VISIBLE_DEVICES": os.environ[AMD_ROUTER_VISIBLE_DEVICES_ENV].strip()
        }
    names = (
        ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")
        if platform == "rocm"
        else ("CUDA_VISIBLE_DEVICES",) if platform == "cuda" else ()
    )
    return {name: os.environ[name] for name in names if name in os.environ}

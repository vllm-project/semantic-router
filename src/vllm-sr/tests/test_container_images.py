import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cli import __version__, container_images  # noqa: E402
from cli.consts import (  # noqa: E402
    VLLM_SR_CONTAINER_IMAGE_CUDA,
    VLLM_SR_CONTAINER_IMAGE_DEFAULT,
    VLLM_SR_CONTAINER_IMAGE_ROCM,
    VLLM_SR_DASHBOARD_CONTAINER_IMAGE_DEFAULT,
    VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT,
    image_tag_for_cli_build,
    image_tag_for_cli_version,
)
from cli.source_revision import SOURCE_REVISION  # noqa: E402


@pytest.fixture(autouse=True)
def clear_runtime_image_env(monkeypatch):
    for env_name in (
        "VLLM_SR_IMAGE",
        "VLLM_SR_ROUTER_IMAGE",
        "VLLM_SR_ENVOY_IMAGE",
        "VLLM_SR_DASHBOARD_IMAGE",
        "VLLM_SR_PLATFORM",
    ):
        monkeypatch.delenv(env_name, raising=False)


@pytest.mark.parametrize(
    ("cli_version", "image_tag"),
    [
        ("0.4.0", "v0.4.0"),
        ("0.4.1", "v0.4.1"),
        ("0.4.0.dev20260924000100", "latest"),
        # `main` carries the next version before its release snapshot exists.
        ("0.6.0", "latest"),
        ("0.5.0.dev20261007063125", "latest"),
        ("unknown", "latest"),
    ],
)
def test_official_image_tag_follows_stable_cli_version(cli_version, image_tag):
    released = {"v0.4"}.__contains__
    assert image_tag_for_cli_version(cli_version, released=released) == image_tag


def test_a_source_install_of_main_runs_the_main_channel_images():
    assert image_tag_for_cli_version("0.6.0") == "latest"


def test_a_release_build_runs_its_release_images():
    assert (
        image_tag_for_cli_version("0.5.0", released={"v0.5"}.__contains__) == "v0.5.0"
    )


def test_a_development_package_runs_the_images_of_its_commit():
    commit = "61c9e248d8b055bd4c07e1e80d8b36ec6048dc7c"
    assert image_tag_for_cli_build("0.5.0.dev20261014021837", commit) == commit
    assert image_tag_for_cli_build("0.5.0.dev20261014021837", "") == "latest"
    assert image_tag_for_cli_build("0.6.0", "") == "latest"
    assert (
        image_tag_for_cli_build("0.5.0", commit, released={"v0.5"}.__contains__)
        == "v0.5.0"
    )


def test_a_source_checkout_records_no_commit():
    assert SOURCE_REVISION == ""


def test_default_runtime_images_match_installed_cli_release(monkeypatch):
    monkeypatch.setattr(container_images, "_ensure_image_available", lambda *_: None)
    expected_tag = image_tag_for_cli_build(__version__, SOURCE_REVISION)

    for platform, repository in (
        ("cpu", "vllm-sr"),
        ("rocm", "vllm-sr-rocm"),
        ("cuda", "vllm-sr-cuda"),
    ):
        images = container_images.get_runtime_images(
            pull_policy="never", platform=platform
        )
        assert images["router"] == (
            f"ghcr.io/vllm-project/semantic-router/{repository}:{expected_tag}"
        )
        assert images["dashboard"] == (
            f"ghcr.io/vllm-project/semantic-router/dashboard:{expected_tag}"
        )


def test_get_runtime_images_falls_back_to_base_image(monkeypatch):
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_resolve_selected_image",
        lambda image, normalized_platform: "base:latest",
    )
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )

    images = container_images.get_runtime_images(pull_policy="never")

    assert images == {
        "router": "base:latest",
        "envoy": "base:latest",
        "dashboard": "base:latest",
    }
    assert ensured == [("base:latest", "never")]


def test_get_runtime_images_prefers_service_specific_env_overrides(monkeypatch):
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_resolve_selected_image",
        lambda image, normalized_platform: "base:latest",
    )
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )
    monkeypatch.setenv("VLLM_SR_ENVOY_IMAGE", "envoy:separate")

    images = container_images.get_runtime_images(pull_policy="ifnotpresent")

    assert images == {
        "router": "base:latest",
        "envoy": "envoy:separate",
        "dashboard": "base:latest",
    }
    assert ensured == [
        ("base:latest", "ifnotpresent"),
        ("envoy:separate", "ifnotpresent"),
    ]


@pytest.mark.parametrize(
    ("options", "environment"),
    [
        ({}, {}),
        ({"platform": "rocm"}, {}),
        ({"image": "custom:dev"}, {"VLLM_SR_ROUTER_IMAGE": "ignored:dev"}),
        ({"image": VLLM_SR_CONTAINER_IMAGE_DEFAULT, "platform": "cuda"}, {}),
        ({"image": "base:dev", "router_image": "router:dev"}, {}),
        ({}, {"VLLM_SR_IMAGE": "pinned:dev", "VLLM_SR_ROUTER_IMAGE": "router:dev"}),
        ({}, {"VLLM_SR_IMAGE": "pinned:dev", "VLLM_SR_PLATFORM": "rocm"}),
    ],
)
def test_the_router_image_serve_checks_with_is_the_one_it_starts(
    monkeypatch, options, environment
):
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    started = container_images.get_runtime_images(pull_policy="never", **options)
    ensured.clear()
    checked = container_images.get_router_image(pull_policy="never", **options)

    assert checked == started["router"]
    assert ensured == [(checked, "never")]


def test_always_pulls_an_image_once_per_command(monkeypatch):
    pulled = []
    monkeypatch.setattr(container_images, "_PULLED_IMAGES", set())
    monkeypatch.setattr(container_images, "container_image_exists", lambda _: True)
    monkeypatch.setattr(
        container_images,
        "container_pull_image",
        lambda image: pulled.append(image) or True,
    )

    container_images.get_router_image(image="router:new", pull_policy="always")
    container_images.get_runtime_images(image="router:new", pull_policy="always")

    assert pulled.count("router:new") == 1
    assert len(pulled) == len(set(pulled))


def test_minimal_runtime_keeps_candidate_router_separate_from_prepared_envoy(
    monkeypatch,
):
    candidate = "semantic-router-ci/vllm-sr:" + "a" * 40
    monkeypatch.setenv("VLLM_SR_IMAGE", candidate)
    monkeypatch.setenv("VLLM_SR_ROUTER_IMAGE", candidate)
    monkeypatch.setenv("VLLM_SR_ENVOY_IMAGE", VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT)
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, policy: ensured.append((image, policy)),
    )

    images = container_images.get_runtime_images(
        router_image=candidate,
        include_dashboard=False,
        pull_policy="ifnotpresent",
    )

    assert images == {
        "router": candidate,
        "envoy": VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT,
    }
    assert ensured == [
        (candidate, "ifnotpresent"),
        (VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT, "ifnotpresent"),
    ]


def test_get_runtime_images_derives_official_envoy_image_from_official_base(
    monkeypatch,
):
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_resolve_selected_image",
        lambda image, normalized_platform: VLLM_SR_CONTAINER_IMAGE_DEFAULT,
    )
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )

    images = container_images.get_runtime_images(pull_policy="never")

    assert images == {
        "router": VLLM_SR_CONTAINER_IMAGE_DEFAULT,
        "envoy": VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT,
        "dashboard": VLLM_SR_DASHBOARD_CONTAINER_IMAGE_DEFAULT,
    }
    assert ensured == [
        (VLLM_SR_CONTAINER_IMAGE_DEFAULT, "never"),
        (VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT, "never"),
        (VLLM_SR_DASHBOARD_CONTAINER_IMAGE_DEFAULT, "never"),
    ]


def test_get_runtime_images_derives_official_envoy_image_from_rocm_base(monkeypatch):
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_resolve_selected_image",
        lambda image, normalized_platform: VLLM_SR_CONTAINER_IMAGE_ROCM,
    )
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )

    images = container_images.get_runtime_images(pull_policy="never", platform="rocm")

    assert images == {
        "router": VLLM_SR_CONTAINER_IMAGE_ROCM,
        "envoy": VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT,
        "dashboard": VLLM_SR_DASHBOARD_CONTAINER_IMAGE_DEFAULT,
    }
    assert ensured == [
        (VLLM_SR_CONTAINER_IMAGE_ROCM, "never"),
        (VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT, "never"),
        (VLLM_SR_DASHBOARD_CONTAINER_IMAGE_DEFAULT, "never"),
    ]


def test_select_image_source_picks_cuda_default_for_nvidia(monkeypatch):
    monkeypatch.delenv("VLLM_SR_IMAGE", raising=False)
    monkeypatch.delenv("VLLM_SR_IMAGE_NVIDIA", raising=False)

    assert (
        container_images._select_image_source(None, "cuda")
        == VLLM_SR_CONTAINER_IMAGE_CUDA
    )


def test_select_image_source_honors_nvidia_env_override(monkeypatch):
    monkeypatch.delenv("VLLM_SR_IMAGE", raising=False)
    monkeypatch.setenv("VLLM_SR_IMAGE_NVIDIA", "my-registry/vllm-sr-cuda:pinned")

    assert (
        container_images._select_image_source(None, "cuda")
        == "my-registry/vllm-sr-cuda:pinned"
    )


def test_get_runtime_images_derives_official_service_images_from_cuda_base(monkeypatch):
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_resolve_selected_image",
        lambda image, normalized_platform: VLLM_SR_CONTAINER_IMAGE_CUDA,
    )
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )

    images = container_images.get_runtime_images(pull_policy="never", platform="cuda")

    assert images == {
        "router": VLLM_SR_CONTAINER_IMAGE_CUDA,
        "envoy": VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT,
        "dashboard": VLLM_SR_DASHBOARD_CONTAINER_IMAGE_DEFAULT,
    }
    assert ensured == [
        (VLLM_SR_CONTAINER_IMAGE_CUDA, "never"),
        (VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT, "never"),
        (VLLM_SR_DASHBOARD_CONTAINER_IMAGE_DEFAULT, "never"),
    ]


def test_get_runtime_images_reuses_official_router_image_from_official_tag(
    monkeypatch,
):
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_resolve_selected_image",
        lambda image, normalized_platform: "ghcr.io/vllm-project/semantic-router/vllm-sr:v1.2.3",
    )
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )

    images = container_images.get_runtime_images(pull_policy="never")

    assert images["router"] == "ghcr.io/vllm-project/semantic-router/vllm-sr:v1.2.3"
    assert ensured == [
        ("ghcr.io/vllm-project/semantic-router/vllm-sr:v1.2.3", "never"),
        (VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT, "never"),
        ("ghcr.io/vllm-project/semantic-router/dashboard:v1.2.3", "never"),
    ]


def test_get_runtime_images_derives_official_dashboard_image_from_official_tag(
    monkeypatch,
):
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_resolve_selected_image",
        lambda image, normalized_platform: "ghcr.io/vllm-project/semantic-router/vllm-sr:v1.2.3",
    )
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )

    images = container_images.get_runtime_images(pull_policy="never")

    assert (
        images["dashboard"] == "ghcr.io/vllm-project/semantic-router/dashboard:v1.2.3"
    )
    assert ensured == [
        ("ghcr.io/vllm-project/semantic-router/vllm-sr:v1.2.3", "never"),
        (VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT, "never"),
        ("ghcr.io/vllm-project/semantic-router/dashboard:v1.2.3", "never"),
    ]


@pytest.mark.parametrize(
    ("source", "repository"),
    [
        ("env", VLLM_SR_CONTAINER_IMAGE_DEFAULT),
        ("env", VLLM_SR_CONTAINER_IMAGE_ROCM),
        ("env", VLLM_SR_CONTAINER_IMAGE_CUDA),
        ("explicit", VLLM_SR_CONTAINER_IMAGE_DEFAULT),
        ("explicit", VLLM_SR_CONTAINER_IMAGE_ROCM),
        ("explicit", VLLM_SR_CONTAINER_IMAGE_CUDA),
    ],
)
def test_get_runtime_images_keeps_official_digest_on_router_only(
    monkeypatch, source, repository
):
    pinned = repository.rsplit(":", 1)[0] + "@sha256:" + "a" * 64
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )
    if source == "env":
        monkeypatch.setenv("VLLM_SR_IMAGE", pinned)
        images = container_images.get_runtime_images(pull_policy="never")
    else:
        images = container_images.get_runtime_images(image=pinned, pull_policy="never")

    assert images == {
        "router": pinned,
        "envoy": VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT,
        "dashboard": VLLM_SR_DASHBOARD_CONTAINER_IMAGE_DEFAULT,
    }
    assert ensured == [
        (pinned, "never"),
        (VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT, "never"),
        (VLLM_SR_DASHBOARD_CONTAINER_IMAGE_DEFAULT, "never"),
    ]


def test_get_runtime_images_keeps_custom_digest_fallback_for_all_services(monkeypatch):
    pinned = "registry.example/all-in-one@sha256:" + "b" * 64
    monkeypatch.setenv("VLLM_SR_IMAGE", pinned)
    monkeypatch.setattr(container_images, "_ensure_image_available", lambda *_: None)

    images = container_images.get_runtime_images(pull_policy="never")

    assert images == {
        "router": pinned,
        "envoy": pinned,
        "dashboard": pinned,
    }


def test_get_runtime_images_prefers_explicit_base_image_only_for_router(monkeypatch):
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_resolve_selected_image",
        lambda image, normalized_platform: image,
    )
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )
    monkeypatch.setenv("VLLM_SR_ROUTER_IMAGE", "router:from-env")

    images = container_images.get_runtime_images(
        image="base:explicit",
        pull_policy="never",
    )

    assert images == {
        "router": "base:explicit",
        "envoy": VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT,
        "dashboard": VLLM_SR_DASHBOARD_CONTAINER_IMAGE_DEFAULT,
    }
    assert ensured == [
        ("base:explicit", "never"),
        (VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT, "never"),
        (VLLM_SR_DASHBOARD_CONTAINER_IMAGE_DEFAULT, "never"),
    ]


def test_get_runtime_images_prefers_service_env_over_explicit_base_for_nonrouter(
    monkeypatch,
):
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_resolve_selected_image",
        lambda image, normalized_platform: image,
    )
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )
    monkeypatch.setenv("VLLM_SR_ROUTER_IMAGE", "router:from-env")
    monkeypatch.setenv("VLLM_SR_ENVOY_IMAGE", "envoy:from-env")
    monkeypatch.setenv("VLLM_SR_DASHBOARD_IMAGE", "dashboard:from-env")

    images = container_images.get_runtime_images(
        image="base:explicit",
        pull_policy="never",
    )

    assert images == {
        "router": "base:explicit",
        "envoy": "envoy:from-env",
        "dashboard": "dashboard:from-env",
    }
    assert ensured == [
        ("base:explicit", "never"),
        ("envoy:from-env", "never"),
        ("dashboard:from-env", "never"),
    ]


def test_get_runtime_images_derives_official_service_images_from_explicit_base_image(
    monkeypatch,
):
    ensured = []
    explicit_base = "ghcr.io/vllm-project/semantic-router/vllm-sr:v9.9.9"
    monkeypatch.setattr(
        container_images,
        "_resolve_selected_image",
        lambda image, normalized_platform: image,
    )
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )

    images = container_images.get_runtime_images(
        image=explicit_base,
        pull_policy="never",
    )

    assert images == {
        "router": explicit_base,
        "envoy": VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT,
        "dashboard": "ghcr.io/vllm-project/semantic-router/dashboard:v9.9.9",
    }
    assert ensured == [
        (explicit_base, "never"),
        (VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT, "never"),
        ("ghcr.io/vllm-project/semantic-router/dashboard:v9.9.9", "never"),
    ]


def test_get_runtime_images_prefers_explicit_service_image_over_explicit_base_image(
    monkeypatch,
):
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_resolve_selected_image",
        lambda image, normalized_platform: image,
    )
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )

    images = container_images.get_runtime_images(
        image="base:explicit",
        envoy_image="envoy:explicit",
        pull_policy="never",
    )

    assert images == {
        "router": "base:explicit",
        "envoy": "envoy:explicit",
        "dashboard": VLLM_SR_DASHBOARD_CONTAINER_IMAGE_DEFAULT,
    }
    assert ensured == [
        ("base:explicit", "never"),
        ("envoy:explicit", "never"),
        (VLLM_SR_DASHBOARD_CONTAINER_IMAGE_DEFAULT, "never"),
    ]


def test_get_runtime_images_can_skip_dashboard_for_minimal_runtime(monkeypatch):
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_resolve_selected_image",
        lambda image, normalized_platform: image,
    )
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )

    images = container_images.get_runtime_images(
        image="base:explicit",
        dashboard_image="dashboard:missing",
        pull_policy="never",
        include_dashboard=False,
    )

    assert images == {
        "router": "base:explicit",
        "envoy": VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT,
    }
    assert ensured == [
        ("base:explicit", "never"),
        (VLLM_SR_ENVOY_CONTAINER_IMAGE_DEFAULT, "never"),
    ]


def test_get_runtime_images_upgrades_router_override_to_rocm_on_amd(monkeypatch):
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_resolve_selected_image",
        lambda image, normalized_platform: "base:latest",
    )
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )

    images = container_images.get_runtime_images(
        router_image="ghcr.io/vllm-project/semantic-router/vllm-sr:custom",
        pull_policy="never",
        platform="rocm",
    )

    assert (
        images["router"] == "ghcr.io/vllm-project/semantic-router/vllm-sr-rocm:custom"
    )
    assert images["envoy"] == "base:latest"
    assert images["dashboard"] == "base:latest"
    assert ensured == [
        ("ghcr.io/vllm-project/semantic-router/vllm-sr-rocm:custom", "never"),
        ("base:latest", "never"),
    ]


def test_resolve_selected_image_upgrades_cpu_image_to_cuda_on_nvidia(monkeypatch):
    monkeypatch.delenv("VLLM_SR_IMAGE", raising=False)

    upgraded = container_images._resolve_selected_image(
        "ghcr.io/vllm-project/semantic-router/vllm-sr:custom", "cuda"
    )

    assert upgraded == "ghcr.io/vllm-project/semantic-router/vllm-sr-cuda:custom"


def test_resolve_selected_image_leaves_nonofficial_image_unchanged_on_nvidia(
    monkeypatch,
):
    monkeypatch.delenv("VLLM_SR_IMAGE", raising=False)

    unchanged = container_images._resolve_selected_image("myco/router:custom", "cuda")

    assert unchanged == "myco/router:custom"


def test_get_runtime_images_upgrades_router_override_to_cuda_on_nvidia(monkeypatch):
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_resolve_selected_image",
        lambda image, normalized_platform: "base:latest",
    )
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )

    images = container_images.get_runtime_images(
        router_image="ghcr.io/vllm-project/semantic-router/vllm-sr:custom",
        pull_policy="never",
        platform="cuda",
    )

    assert (
        images["router"] == "ghcr.io/vllm-project/semantic-router/vllm-sr-cuda:custom"
    )
    assert images["envoy"] == "base:latest"
    assert images["dashboard"] == "base:latest"
    assert ensured == [
        ("ghcr.io/vllm-project/semantic-router/vllm-sr-cuda:custom", "never"),
        ("base:latest", "never"),
    ]


def test_get_runtime_images_leaves_nonofficial_router_override_unchanged_on_amd(
    monkeypatch,
):
    ensured = []
    monkeypatch.setattr(
        container_images,
        "_resolve_selected_image",
        lambda image, normalized_platform: "base:latest",
    )
    monkeypatch.setattr(
        container_images,
        "_ensure_image_available",
        lambda image, pull_policy: ensured.append((image, pull_policy)),
    )

    images = container_images.get_runtime_images(
        router_image="router:custom",
        pull_policy="never",
        platform="rocm",
    )

    assert images["router"] == "router:custom"
    assert images["envoy"] == "base:latest"
    assert images["dashboard"] == "base:latest"
    assert ensured == [
        ("router:custom", "never"),
        ("base:latest", "never"),
    ]

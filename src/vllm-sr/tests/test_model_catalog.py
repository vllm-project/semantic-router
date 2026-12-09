"""Focused contracts for the packaged built-in virtual-model catalog."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from cli import model_catalog
from cli.model_bundle import MODEL_BUNDLE_FILES, model_bundle_digest
from cli.model_catalog import (
    CatalogComponentVersions,
    ModelCatalogError,
    available_catalog_versions,
    find_catalog_model,
    load_model_catalog,
)
from cli.model_catalog_export import packaged_model_catalog_document

DEFAULT_MODEL = "vllm-sr/software-engineering"
LITE_MODEL = "vllm-sr/private-assistant"
FLASH_MODEL = "vllm-sr/research"
CATALOG_MODELS = {
    f"vllm-sr/{recipe}"
    for recipe in (
        "business",
        "hardware-engineering",
        "information-technology",
        "operations",
        "private-assistant",
        "research",
        "sales-marketing",
        "software-engineering",
        "solutions",
    )
}
CATALOG_PROTOCOLS = (
    "openai/chat-completions@1",
    "openai/responses@1",
    "anthropic/messages@1",
)


def _system_prompts(value: Any) -> list[str]:
    prompts: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "system_prompt" and isinstance(item, str):
                prompts.append(item)
            else:
                prompts.extend(_system_prompts(item))
    elif isinstance(value, list):
        for item in value:
            prompts.extend(_system_prompts(item))
    return prompts


def _target_at(document: dict[str, Any], path: tuple[str | int, ...]) -> Any:
    target: Any = document
    for part in path:
        target = target[part]
    return target


def _first_virtual_model(document: dict[str, Any]) -> dict[str, Any]:
    return next(model for model in document["models"] if model["kind"] == "virtual")


def _catalog_target_at(document: dict[str, Any], path: tuple[str | int, ...]) -> Any:
    """Resolve legacy model index zero as the first CLI virtual model.

    The shared snapshot intentionally orders physical cards independently from
    virtual recipe bundles. Mutation tests must select by kind rather than
    depending on either projection's ordering.
    """

    if len(path) >= 2 and path[0:2] == ("models", 0):
        virtual_index = document["models"].index(_first_virtual_model(document))
        path = ("models", virtual_index, *path[2:])
    return _target_at(document, path)


def _stage_catalog_asset(
    source_version,
    fixture_version: Path,
    asset: dict[str, Any],
    document: dict[str, Any],
    mutate_asset: Callable[[str, dict[str, Any]], None] | None,
) -> None:
    bundle = asset.get("bundle")
    if not isinstance(bundle, str) or Path(bundle).name != bundle:
        return
    fixture_bundle = fixture_version / bundle
    fixture_bundle.mkdir()
    for name in MODEL_BUNDLE_FILES:
        fixture_bundle.joinpath(name).write_bytes(
            source_version.joinpath(bundle, name).read_bytes()
        )
    if mutate_asset is not None:
        _mutate_staged_catalog_asset(
            fixture_bundle, bundle, asset, document, mutate_asset
        )


def _mutate_staged_catalog_asset(
    fixture_bundle: Path,
    bundle: str,
    asset: dict[str, Any],
    document: dict[str, Any],
    mutate_asset: Callable[[str, dict[str, Any]], None],
) -> None:
    config_path = fixture_bundle / "config.yaml"
    asset_document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    mutate_asset(bundle, asset_document)
    config_path.write_text(
        yaml.safe_dump(asset_document, sort_keys=False), encoding="utf-8"
    )
    digest = model_bundle_digest(fixture_bundle)
    asset["sha256"] = digest
    for model in document.get("models", []):
        if model.get("asset") == asset.get("id"):
            model["verification"]["asset_sha256"] = digest


def _load_mutated_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutate: Callable[[dict[str, Any]], None],
    mutate_asset: Callable[[str, dict[str, Any]], None] | None = None,
) -> None:
    packaged_root = model_catalog._model_assets_root()
    source_version = packaged_root.joinpath("latest")
    document = yaml.safe_load(
        source_version.joinpath("catalog.yaml").read_text(encoding="utf-8")
    )
    mutate(document)

    fixture_root = tmp_path / "model-assets"
    fixture_version = fixture_root / "latest"
    fixture_version.mkdir(parents=True)
    for asset in document.get("assets", []):
        _stage_catalog_asset(
            source_version, fixture_version, asset, document, mutate_asset
        )

    (fixture_version / "catalog.yaml").write_text(
        yaml.safe_dump(document, sort_keys=False), encoding="utf-8"
    )
    monkeypatch.setattr(model_catalog.resources, "files", lambda package: fixture_root)
    load_model_catalog("latest")


def test_packaged_latest_catalog_is_verified() -> None:
    assert available_catalog_versions()[0] == "latest"

    catalog = load_model_catalog("latest")

    assert catalog.version == "latest"
    assert catalog.channel == "latest"
    assert catalog.default_model == DEFAULT_MODEL
    assert catalog.enabled_models == (DEFAULT_MODEL,)
    assert {model.id for model in catalog.models} == CATALOG_MODELS
    assert all(model.protocols == CATALOG_PROTOCOLS for model in catalog.models)
    assert all(model.compatibility.compatible for model in catalog.models)
    assert all(model.verified for model in catalog.models)


def test_virtual_models_do_not_advertise_non_chat_protocols() -> None:
    protocols = [
        {"id": "openai/chat-completions@1", "capabilities": ["chat", "streaming"]},
        {"id": "openai/audio-speech@1", "capabilities": ["speech_generation"]},
        {"id": "openai/embeddings@1", "capabilities": ["embeddings"]},
    ]

    assert model_catalog._parse_catalog_protocols(protocols) == (
        "openai/chat-completions@1",
    )


def test_packaged_catalog_loader_reads_the_catalog_as_safe_load_does() -> None:
    text = (
        model_catalog._model_assets_root()
        .joinpath("latest", "catalog.yaml")
        .read_text(encoding="utf-8")
    )
    expected = yaml.safe_load(text)

    assert yaml.load(text, Loader=model_catalog._CATALOG_LOADER) == expected


def test_native_protocol_does_not_expand_chat_recipe_interfaces() -> None:
    shared = packaged_model_catalog_document()
    assert any(
        protocol["id"] == "vllm-sr/systemone@1" for protocol in shared["protocols"]
    )
    assert all(
        "vllm-sr/systemone@1" not in model.protocols
        for model in load_model_catalog("latest").models
    )


def test_model_assets_root_supports_shallow_installed_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packaged_root = tmp_path / "cli" / "model_assets"
    packaged_version = packaged_root / "latest"
    packaged_version.mkdir(parents=True)
    packaged_version.joinpath("catalog.yaml").write_text("schema_version: test\n")

    monkeypatch.setattr(model_catalog, "__file__", "/app/cli/model_catalog.py")
    monkeypatch.setattr(model_catalog.resources, "files", lambda package: packaged_root)

    assert (
        Path(str(model_catalog._model_assets_root())).resolve()
        == packaged_root.resolve()
    )


def _source_checkout(tmp_path: Path, stage_body: str) -> Path:
    """A repository whose CLI package has no staged catalog, and its stager."""
    package = tmp_path / "src" / "vllm-sr" / "cli"
    assets = package / "model_assets"
    assets.mkdir(parents=True)
    stager = tmp_path / "tools" / "release" / "stage_model_catalog_package.py"
    stager.parent.mkdir(parents=True)
    stager.write_text(
        f"from pathlib import Path\n\nASSETS = Path({str(assets)!r})\n\n\n"
        f"def stage():\n{stage_body}",
        encoding="utf-8",
    )
    return package


def test_a_source_checkout_stages_its_catalog_on_first_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = _source_checkout(
        tmp_path,
        "    (ASSETS / 'latest').mkdir()\n"
        "    (ASSETS / 'latest' / 'catalog.yaml').write_text('schema_version: test')\n"
        "    return 0\n",
    )
    assets = package / "model_assets"
    monkeypatch.setattr(model_catalog, "__file__", str(package / "model_catalog.py"))
    monkeypatch.setattr(model_catalog.resources, "files", lambda package: assets)

    assert Path(str(model_catalog._model_assets_root())).resolve() == assets.resolve()
    assert (assets / "latest" / "catalog.yaml").is_file()


def test_a_source_checkout_that_cannot_stage_its_catalog_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = _source_checkout(
        tmp_path, "    raise RuntimeError('recipes/ is missing')\n"
    )
    monkeypatch.setattr(model_catalog, "__file__", str(package / "model_catalog.py"))
    monkeypatch.setattr(
        model_catalog.resources, "files", lambda package_name: package / "model_assets"
    )

    with pytest.raises(
        ModelCatalogError, match="from recipes/ failed: recipes/ is missing"
    ):
        model_catalog._model_assets_root()


def test_catalog_virtual_projection_is_independent_of_model_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def mutate(document: dict[str, Any]) -> None:
        document["models"].reverse()

    _load_mutated_catalog(tmp_path, monkeypatch, mutate)


def test_packaged_catalog_export_is_complete_and_config_independent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("not: [valid", encoding="utf-8")

    document = packaged_model_catalog_document()

    assert document["catalogs"] == [
        {
            "catalog_version": "latest",
            "channel": "latest",
            "default_model": DEFAULT_MODEL,
            "enabled_models": [DEFAULT_MODEL],
            "default_intelligence_index": "vllm-sr/intelligence@1.0.0",
        }
    ]
    assert {model["kind"] for model in document["models"]} == {
        "physical",
        "virtual",
    }
    virtual_models = [
        model for model in document["models"] if model["kind"] == "virtual"
    ]
    assert {model["id"] for model in virtual_models} == CATALOG_MODELS
    assert all(model["verification"]["status"] == "claimed" for model in virtual_models)


def test_packaged_recipes_do_not_inject_system_prompts() -> None:
    packaged_root = model_catalog._model_assets_root()
    for asset in load_model_catalog("latest").assets.values():
        document = yaml.safe_load(
            packaged_root.joinpath("latest", asset["bundle"], "config.yaml").read_text(
                encoding="utf-8"
            )
        )
        for recipe in document["recipes"]:
            assert (
                _system_prompts(recipe) == []
            ), f"{recipe['name']} must not change the model's system prompt"


@pytest.mark.parametrize(
    ("component_versions", "reason"),
    [
        (CatalogComponentVersions(cli="0.2.9", router="0.3.0"), "requires cli"),
        (CatalogComponentVersions(cli="0.3.0", router="0.2.9"), "requires router"),
    ],
)
def test_catalog_evaluates_cli_and_router_versions_independently(
    component_versions: CatalogComponentVersions, reason: str
) -> None:
    catalog = load_model_catalog("latest", component_versions=component_versions)

    assert all(not model.compatibility.compatible for model in catalog.models)
    assert all(reason in model.compatibility.reason for model in catalog.models)
    assert all(model.verified for model in catalog.models)


@pytest.mark.parametrize(
    ("component_versions", "compatible", "reason"),
    [
        (
            CatalogComponentVersions(cli="0.3.0-rc.1", router="0.3.0"),
            False,
            "requires cli >= 0.3.0",
        ),
        (
            CatalogComponentVersions(cli="0.5.0-rc.1", router="0.3.0"),
            True,
            "compatible",
        ),
        # A PEP 440 dev build precedes its release, as a prerelease does.
        (
            CatalogComponentVersions(
                cli="0.5.0.dev20261007063125", router="0.5.0.dev20261007063125"
            ),
            True,
            "compatible",
        ),
        (
            CatalogComponentVersions(cli="0.3.0.dev1", router="0.3.0"),
            False,
            "requires cli >= 0.3.0",
        ),
    ],
)
def test_catalog_uses_semver_prerelease_precedence(
    component_versions: CatalogComponentVersions,
    compatible: bool,
    reason: str,
) -> None:
    catalog = load_model_catalog("latest", component_versions=component_versions)

    assert all(model.compatibility.compatible is compatible for model in catalog.models)
    assert all(model.compatibility.reason == reason for model in catalog.models)
    assert all(model.verified for model in catalog.models)


def test_catalog_accepts_a_prerelease_to_release_version_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def mutate(document: dict[str, Any]) -> None:
        document["compatibility"]["cli"] = {
            "min": "0.4.0-rc.1",
            "max_exclusive": "0.4.0",
        }

    _load_mutated_catalog(tmp_path, monkeypatch, mutate)


def test_available_catalog_versions_keeps_latest_first_and_sorts_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_root = tmp_path / "model-assets"
    for version in ("v1.2", "latest", "v1.10", "invalid"):
        version_root = fixture_root / version
        version_root.mkdir(parents=True)
        (version_root / "catalog.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(model_catalog.resources, "files", lambda package: fixture_root)

    assert available_catalog_versions() == ("latest", "v1.10", "v1.2")


def test_find_catalog_model_returns_public_binding_metadata() -> None:
    catalog, model = find_catalog_model(FLASH_MODEL)

    assert catalog.channel == "latest"
    assert model.id == FLASH_MODEL
    assert model.entrypoint == FLASH_MODEL
    assert model.recipe == "research"
    assert model.catalog_version == "latest"
    assert model.verification["authority"]


def test_packaged_catalog_roles_cover_each_recipe_provider_reference() -> None:
    catalog = load_model_catalog("latest")

    assert {model.id for model in catalog.models} == CATALOG_MODELS


def test_missing_catalog_version_fails_closed() -> None:
    with pytest.raises(ModelCatalogError, match="is not installed"):
        load_model_catalog("v9.9")


@pytest.mark.parametrize(
    "path",
    (
        (),
        ("defaults",),
        ("compatibility",),
        ("compatibility", "cli"),
        ("assets", 0),
        ("models", 0),
        ("models", 0, "roles", 0),
        ("models", 0, "verification"),
    ),
)
def test_catalog_rejects_unknown_fields_at_every_manifest_layer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: tuple[str | int, ...],
) -> None:
    def mutate(document: dict[str, Any]) -> None:
        _catalog_target_at(document, path)["unexpected_contract"] = True

    with pytest.raises(ModelCatalogError, match="unknown fields: unexpected_contract"):
        _load_mutated_catalog(tmp_path, monkeypatch, mutate)


def test_catalog_rejects_unknown_fields_in_model_compatibility_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def mutate(document: dict[str, Any]) -> None:
        _first_virtual_model(document)["compatibility"] = {
            "cli": {"min": "0.3.0", "unsupported_bound": "0.4.0"}
        }

    with pytest.raises(ModelCatalogError, match="unknown fields: unsupported_bound"):
        _load_mutated_catalog(tmp_path, monkeypatch, mutate)


@pytest.mark.parametrize("field", ("api_key", "auth_token", "client_secret"))
def test_catalog_rejects_secret_like_manifest_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    def mutate(document: dict[str, Any]) -> None:
        _first_virtual_model(document)[field] = "must-not-enter-a-package"

    with pytest.raises(ModelCatalogError, match=rf"secret-like field: .*\.{field}"):
        _load_mutated_catalog(tmp_path, monkeypatch, mutate)


@pytest.mark.parametrize(
    "literal",
    (
        "Bearer abcdefghijklmnopqrstuvwxyz",
        "https://catalog-user:catalog-password@example.invalid/models",
        "api_key=" + "sk" + "-abcdefghijklmnopqrstuvwxyz012345",
    ),
)
def test_catalog_rejects_credential_like_literals_without_echoing_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    literal: str,
) -> None:
    def mutate(document: dict[str, Any]) -> None:
        _first_virtual_model(document)["description"] = literal

    with pytest.raises(
        ModelCatalogError, match=r"credential-like literal at .*\.description"
    ) as raised:
        _load_mutated_catalog(tmp_path, monkeypatch, mutate)
    assert literal not in str(raised.value)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    (
        (("catalog_version",), "0.4", "vMAJOR.MINOR"),
        (("release",), "v0.5", "latest catalog must use"),
        (("channel",), "preview", "unsupported value"),
        (("compatibility", "cli", "min"), "v0.3", "semantic version"),
        (("assets", 0, "id"), "../mom", "lowercase slug"),
        (("assets", 0, "bundle"), "../mom", "lowercase slug"),
        (("models", 0, "id"), "mom-v1", "public model ID"),
        (("models", 0, "kind"), "concrete", "unsupported value"),
        (("models", 0, "family"), "MoM", "lowercase slug"),
        (("models", 0, "policy_version"), "1", "semantic version"),
        (("protocols", 0, "id"), "openai", "unsupported values"),
        (
            ("models", 0, "roles", 0, "minimum_candidates"),
            0,
            "must be a positive integer",
        ),
    ),
)
def test_catalog_rejects_invalid_identity_version_enum_and_cardinality(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: tuple[str | int, ...],
    value: Any,
    message: str,
) -> None:
    def mutate(document: dict[str, Any]) -> None:
        parent = _catalog_target_at(document, path[:-1])
        parent[path[-1]] = value

    with pytest.raises(ModelCatalogError, match=message):
        _load_mutated_catalog(tmp_path, monkeypatch, mutate)


def test_catalog_allows_additional_recommended_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def mutate(document: dict[str, Any]) -> None:
        lite = next(model for model in document["models"] if model["id"] == LITE_MODEL)
        lite["roles"][0]["recommended_pool"].append("operator/alternative-model")

    _load_mutated_catalog(tmp_path, monkeypatch, mutate)


@pytest.mark.parametrize("version", ("../latest", "v1.2.3", "preview"))
def test_catalog_rejects_invalid_resource_version_before_path_resolution(
    version: str,
) -> None:
    with pytest.raises(ModelCatalogError, match="catalog version is invalid"):
        load_model_catalog(version)

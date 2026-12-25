from __future__ import annotations

import copy
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

MODULE_PATH = Path(__file__).resolve().parents[1] / "generate_model_catalog.py"
SPEC = importlib.util.spec_from_file_location("generate_model_catalog", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
catalog = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = catalog
SPEC.loader.exec_module(catalog)

from catalog_provider_definitions import CLIENT_REGISTRIES  # noqa: E402

CLIENT_CHECK_FIELDS = ("router", "client", "backend", "operation", "stream", "obtained")


def _client_check(obtained: str = "replayed", **overrides: Any) -> dict[str, Any]:
    check: dict[str, Any] = {
        "router": "3aae896667154d7e0377dcf0a65e44776ae39527",
        "client": {"package": "pypi/openai", "version": "3.76.1"},
        "backend": "ollama 0.40.17",
        "operation": "openai/chat-completions@1#create",
        "stream": True,
        "obtained": obtained,
    }
    if obtained == "replayed":
        check["fixture"] = "providers/ollama-0.40.17-chat-tool-call-stream.sse"
    check.update(overrides)
    return check


class ModelCatalogValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protocols = [
            {
                "id": "openai/chat-completions@1",
                "operations": [
                    {"id": "create", "method": "POST", "path": "/v1/chat/completions"},
                    {"id": "list_models", "method": "GET", "path": "/v1/models"},
                ],
            }
        ]

    def test_virtual_model_pool_can_reference_operator_defined_models(self) -> None:
        catalog._validate_virtual_model_role(
            {
                "name": "private",
                "required": True,
                "minimum_candidates": 1,
                "traits": ["local_only"],
                "recommended_pool": ["operator/private-model"],
            },
            "models[0].roles[0]",
        )

    def test_virtual_model_recommendations_do_not_satisfy_required_assignments(
        self,
    ) -> None:
        resources = catalog._load_json(catalog.RESOURCE_SCHEMA_PATH)
        role_schema = {
            **resources["$defs"]["models"]["items"]["properties"]["roles"]["items"],
            "$defs": resources["$defs"],
        }
        role = {
            "name": "review",
            "required": True,
            "minimum_candidates": 2,
            "traits": ["reasoning"],
        }
        for advisory in (
            {},
            {"recommended_pool": []},
            {"recommended_pool": ["operator/model"]},
        ):
            with self.subTest(advisory=advisory):
                candidate = {**role, **advisory}
                catalog._validate_schema(candidate, role_schema, "role")
                catalog._validate_virtual_model_role(candidate, "role")
                self.assertEqual(candidate["minimum_candidates"], 2)

        source = {
            "kind": "virtual",
            "asset": "example",
            "verification": {},
            "roles": [role],
        }
        generated = catalog._generated_models(
            {"models": [source]}, [{"id": "example", "sha256": "sha256:example"}]
        )[0]
        self.assertEqual(generated["roles"][0]["recommended_pool"], [])
        self.assertNotIn("recommended_pool", source["roles"][0])

        for minimum in (0, -1, True, 1.5, None):
            with (
                self.subTest(minimum=minimum),
                self.assertRaises(catalog.CatalogBuildError),
            ):
                catalog._validate_virtual_model_role(
                    {**role, "minimum_candidates": minimum}, "role"
                )

        for pool in (None, ["operator/model", "operator/model"], ["../model"]):
            with (
                self.subTest(pool=pool),
                self.assertRaises(catalog.CatalogBuildError),
            ):
                catalog._validate_schema(
                    {**role, "recommended_pool": pool}, role_schema, "role"
                )

    def test_physical_chat_models_require_routing_metadata(self) -> None:
        model = {
            "distribution": {"type": "open_weights"},
            "verification": {"source": "https://models.example/model"},
            "capabilities": ["chat"],
            "parameter_size": "7B",
            "limits": {},
        }
        with self.assertRaisesRegex(
            catalog.CatalogBuildError,
            "limits.context_window_size is required for chat models",
        ):
            catalog._validate_physical_model(model, "models[0]")

        model["limits"] = {"context_window_size": 131072}
        model["parameter_size"] = ""
        with self.assertRaisesRegex(
            catalog.CatalogBuildError,
            "parameter_size is required for open-weight models",
        ):
            catalog._validate_physical_model(model, "models[0]")

        model["parameter_size"] = "7B"
        catalog._validate_physical_model(model, "models[0]")

    def test_creator_inventory_policy_ignores_virtual_recipe_publishers(self) -> None:
        manifest = {
            "inventory": {
                "physical": {
                    "strategy": "curated_creator_companies",
                    "default_min_representatives": 2,
                    "creators": [
                        {
                            "publisher": "Acme Models",
                            "representative_models": ["acme/one", "acme/two"],
                        },
                        {
                            "publisher": "New Lab",
                            "min_representatives": 1,
                            "representative_models": ["new/one"],
                        },
                    ],
                }
            }
        }
        models = [
            {
                "id": "acme/one",
                "kind": "physical",
                "publisher": "Acme Models",
                "lifecycle": "active",
            },
            {
                "id": "acme/two",
                "kind": "physical",
                "publisher": "Acme Models",
                "lifecycle": "experimental",
            },
            {
                "id": "new/one",
                "kind": "physical",
                "publisher": "New Lab",
                "lifecycle": "active",
            },
            {
                "id": "vllm-sr/virtual",
                "kind": "virtual",
                "publisher": "vllm-sr.ai",
                "lifecycle": "active",
            },
        ]

        catalog._validate_inventory_policy(manifest, models)

    def test_creator_inventory_policy_rejects_long_tail_and_shallow_entries(
        self,
    ) -> None:
        manifest = {
            "inventory": {
                "physical": {
                    "strategy": "curated_creator_companies",
                    "default_min_representatives": 2,
                    "creators": [
                        {
                            "publisher": "Acme Models",
                            "representative_models": ["acme/one", "acme/two"],
                        }
                    ],
                }
            }
        }
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "unlisted physical creators: Obscure Lab"
        ):
            catalog._validate_inventory_policy(
                manifest,
                [
                    {
                        "id": "acme/one",
                        "kind": "physical",
                        "publisher": "Acme Models",
                        "lifecycle": "active",
                    },
                    {
                        "id": "obscure/one",
                        "kind": "physical",
                        "publisher": "Obscure Lab",
                        "lifecycle": "active",
                    },
                ],
            )
        with self.assertRaisesRegex(
            catalog.CatalogBuildError,
            r"representative model 'acme/two' is missing or removed",
        ):
            catalog._validate_inventory_policy(
                manifest,
                [
                    {
                        "id": "acme/one",
                        "kind": "physical",
                        "publisher": "Acme Models",
                        "lifecycle": "active",
                    }
                ],
            )

        shallow_manifest = {
            "inventory": {
                "physical": {
                    "strategy": "curated_creator_companies",
                    "default_min_representatives": 2,
                    "creators": [
                        {
                            "publisher": "Acme Models",
                            "representative_models": ["acme/one"],
                        }
                    ],
                }
            }
        }
        with self.assertRaisesRegex(
            catalog.CatalogBuildError,
            r"representative_models has 1 models \(minimum 2\)",
        ):
            catalog._validate_inventory_policy(
                shallow_manifest,
                [
                    {
                        "id": "acme/one",
                        "kind": "physical",
                        "publisher": "Acme Models",
                        "lifecycle": "active",
                    }
                ],
            )

    def test_creator_inventory_policy_rejects_wrong_or_stale_representatives(
        self,
    ) -> None:
        manifest = {
            "inventory": {
                "physical": {
                    "strategy": "curated_creator_companies",
                    "default_min_representatives": 1,
                    "creators": [
                        {
                            "publisher": "Acme Models",
                            "representative_models": ["new/one"],
                        },
                        {
                            "publisher": "New Lab",
                            "representative_models": ["new/one"],
                        },
                    ],
                }
            }
        }
        models = [
            {
                "id": "acme/old",
                "kind": "physical",
                "publisher": "Acme Models",
                "lifecycle": "active",
            },
            {
                "id": "new/one",
                "kind": "physical",
                "publisher": "New Lab",
                "lifecycle": "active",
            },
        ]
        with self.assertRaisesRegex(
            catalog.CatalogBuildError,
            r"creator 'Acme Models' cannot claim representative model 'new/one'",
        ):
            catalog._validate_inventory_policy(manifest, models)

        manifest["inventory"]["physical"]["creators"][0]["representative_models"] = [
            "acme/old"
        ]
        models[0]["lifecycle"] = "deprecated"
        with self.assertRaisesRegex(
            catalog.CatalogBuildError,
            r"representative model 'acme/old' must be current",
        ):
            catalog._validate_inventory_policy(manifest, models)

    def test_model_layout_stays_inside_catalog_and_uses_one_file_per_creator(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            physical_root = Path(directory) / "repository"
            physical_root.mkdir()
            repo_root = Path(directory) / "workspace"
            repo_root.symlink_to(physical_root, target_is_directory=True)
            source_root = repo_root / "config" / "catalog"
            model_root = source_root / "resources" / "models"
            single_root = model_root / "single"
            single_root.mkdir(parents=True)
            (single_root / "acme-a.yaml").write_text(
                "kind: physical\npublisher: Acme Models\n", encoding="utf-8"
            )
            (single_root / "acme-b.yaml").write_text(
                "kind: physical\npublisher: Acme Models\n", encoding="utf-8"
            )
            manifest = {"resources": {"models": "resources/models"}}

            with self.assertRaisesRegex(
                catalog.CatalogBuildError,
                r"physical model creator 'Acme Models' must use one file",
            ):
                catalog._validate_model_resource_layout_impl(
                    manifest, source_root, repo_root
                )

            (single_root / "acme-b.yaml").unlink()
            (model_root / "virtual").mkdir()
            with self.assertRaisesRegex(
                catalog.CatalogBuildError, "the virtual models come from recipes/"
            ):
                catalog._validate_model_resource_layout_impl(
                    manifest, source_root, repo_root
                )

            escaped = {"resources": {"models": "../../outside-models"}}
            with self.assertRaisesRegex(
                catalog.CatalogBuildError, "resources.models escapes config/catalog"
            ):
                catalog._validate_model_resource_layout_impl(
                    escaped, source_root, repo_root
                )

    def test_evaluation_layout_matches_model_kind_and_creator_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo_root = Path(directory)
            source_root = repo_root / "config" / "catalog"
            model_root = source_root / "resources" / "models"
            evaluation_root = source_root / "resources" / "evaluations"
            for root in (
                model_root / "single",
                evaluation_root / "single",
                evaluation_root / "virtual",
            ):
                root.mkdir(parents=True)
            (model_root / "single" / "acme.yaml").write_text(
                "id: acme/one\nkind: physical\npublisher: Acme Models\n",
                encoding="utf-8",
            )
            misplaced = evaluation_root / "single" / "other.yaml"
            misplaced.write_text("model: acme/one\n", encoding="utf-8")
            manifest = {
                "resources": {
                    "models": "resources/models",
                    "evaluations": "resources/evaluations",
                }
            }

            with self.assertRaisesRegex(
                catalog.CatalogBuildError,
                r"evaluation for 'acme/one' must live in evaluations/single/acme.yaml",
            ):
                catalog._validate_evaluation_resource_layout_impl(
                    manifest, source_root, repo_root
                )

    def test_schema_failure_reports_the_resource_path(self) -> None:
        schema = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["id"],
            "properties": {"id": {"type": "string", "minLength": 1}},
        }
        with self.assertRaisesRegex(catalog.CatalogBuildError, r"provider\.id"):
            catalog._validate_schema({"id": ""}, schema, "provider")

    def test_provider_reasoning_transport_is_a_known_semantic_adapter(self) -> None:
        provider = {
            "id": "example",
            "category": "model_api",
            "support_tier": "compatible",
            "protocols": ["openai/chat-completions@1"],
            "default_protocol": "openai/chat-completions@1",
            "supported_operations": ["openai/chat-completions@1#create"],
            "reasoning_transport": "hostname_switch",
            "auth": {
                "strategy": "bearer",
                "header": "Authorization",
                "prefix": "Bearer",
            },
            "presentation": {"logo": "monogram", "monogram": "E", "monochrome": True},
            "conformance": {"status": "unverified"},
        }
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "reasoning_transport is unsupported"
        ):
            catalog._validate_providers([provider], self.protocols)

        provider["reasoning_transport"] = "reasoning_object"
        catalog._validate_providers([provider], self.protocols)

    def test_featured_is_repository_owned_provider_presentation(self) -> None:
        provider = {
            "id": "example",
            "category": "model_api",
            "support_tier": "compatible",
            "protocols": ["openai/chat-completions@1"],
            "default_protocol": "openai/chat-completions@1",
            "supported_operations": ["openai/chat-completions@1#create"],
            "auth": {
                "strategy": "bearer",
                "header": "Authorization",
                "prefix": "Bearer",
            },
            "presentation": {
                "logo": "monogram",
                "monogram": "E",
                "monochrome": True,
                "featured": True,
            },
            "conformance": {"status": "unverified"},
        }
        catalog._validate_providers([provider], self.protocols)

        provider["presentation"]["featured"] = "yes"
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "featured must be a boolean"
        ):
            catalog._validate_providers([provider], self.protocols)

        provider["presentation"]["featured"] = True
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "unknown fields: featured"
        ):
            catalog._validate_provider_presentation(provider, "models[0]")

    def test_provider_operations_are_explicit_protocol_subsets(self) -> None:
        provider = {
            "id": "example",
            "category": "model_api",
            "support_tier": "compatible",
            "protocols": ["openai/chat-completions@1"],
            "default_protocol": "openai/chat-completions@1",
            "supported_operations": ["openai/chat-completions@1#delete_model"],
            "auth": {
                "strategy": "bearer",
                "header": "Authorization",
                "prefix": "Bearer",
            },
            "presentation": {"logo": "monogram", "monogram": "E", "monochrome": True},
            "conformance": {"status": "unverified"},
        }
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "unknown or duplicate operation"
        ):
            catalog._validate_providers([provider], self.protocols)

    def test_provider_operation_override_keys_are_disjoint(self) -> None:
        operation = "openai/chat-completions@1#create"
        provider = {
            "id": "example",
            "category": "model_api",
            "support_tier": "compatible",
            "protocols": ["openai/chat-completions@1"],
            "default_protocol": "openai/chat-completions@1",
            "supported_operations": [
                operation,
                "openai/chat-completions@1#list_models",
            ],
            "path_overrides": {operation: "/chat/completions"},
            "operation_overrides": {
                "openai/chat-completions@1#list_models": {"path": "/models"}
            },
            "auth": {
                "strategy": "bearer",
                "header": "Authorization",
                "prefix": "Bearer",
            },
            "presentation": {"logo": "monogram", "monogram": "E", "monochrome": True},
            "conformance": {"status": "unverified"},
        }
        catalog._validate_providers([provider], self.protocols)

        for path in ("/chat/completions", "/different"):
            with self.subTest(path=path):
                provider["operation_overrides"][operation] = {"path": path}
                with self.assertRaisesRegex(
                    catalog.CatalogBuildError,
                    "both path_overrides and operation_overrides",
                ):
                    catalog._validate_providers([provider], self.protocols)

    def _provider_with_checks(self, *checks: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": "example",
            "display_name": "Example",
            "description": "An example runtime.",
            "category": "private_runtime",
            "support_tier": "runtime",
            "protocols": ["openai/chat-completions@1"],
            "default_protocol": "openai/chat-completions@1",
            "supported_operations": [
                "openai/chat-completions@1#create",
                "openai/chat-completions@1#list_models",
            ],
            "auth": {"strategy": "none", "header": "", "prefix": ""},
            "presentation": {"logo": "monogram", "monogram": "E", "monochrome": True},
            "conformance": {
                "status": "live_verified",
                "verified_at": "2026-11-21",
                "checks": list(checks),
            },
        }

    def _validate_provider_schema(self, provider: dict[str, Any]) -> None:
        resources = catalog._load_json(catalog.RESOURCE_SCHEMA_PATH)
        schema = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$defs": resources["$defs"],
            "$ref": "#/$defs/providers",
        }
        catalog._validate_schema([provider], schema, "providers")

    def test_conformance_checks_record_how_each_result_was_obtained(self) -> None:
        provider = self._provider_with_checks(
            _client_check(),
            _client_check(
                fixture="providers/ollama-0.40.17-chat-llama3.2-tool-call-stream.sse"
            ),
            _client_check("observed_live"),
            _client_check(
                backend="openrouter",
                fixture=(
                    "golden/capability/061-chat-openrouter-reasoning-details-stream-in"
                    ".json#openrouter_gemini_recorded_tool_turn"
                ),
            ),
            _client_check("observed_live", stream=False, router="sha256:" + "a" * 64),
            _client_check(
                "not_run", client={"package": "npm/openai", "version": "7.82.1"}
            ),
        )
        catalog._validate_providers([provider], self.protocols)
        self._validate_provider_schema(provider)

    def test_a_not_run_check_has_no_other_row(self) -> None:
        for first, second in (
            ("not_run", "replayed"),
            ("replayed", "not_run"),
            ("not_run", "observed_live"),
            ("observed_live", "not_run"),
        ):
            with self.subTest(first=first, second=second):
                provider = self._provider_with_checks(
                    _client_check(first), _client_check(second)
                )
                with self.assertRaisesRegex(
                    catalog.CatalogBuildError,
                    r"\[1\] and .*\[0\] list the same check, but a not_run row must",
                ):
                    catalog._validate_providers([provider], self.protocols)
        provider = self._provider_with_checks(
            _client_check("not_run"), _client_check("not_run")
        )
        with self.assertRaisesRegex(catalog.CatalogBuildError, "repeats an earlier"):
            catalog._validate_providers([provider], self.protocols)

    def _assert_client_accepted(self, package: str, version: str) -> None:
        check = _client_check(client={"package": package, "version": version})
        provider = self._provider_with_checks(check)
        catalog._validate_providers([provider], self.protocols)
        self._validate_provider_schema(provider)

    def _assert_client_rejected(self, package: str, version: str, message: str) -> None:
        check = _client_check(client={"package": package, "version": version})
        provider = self._provider_with_checks(check)
        with self.assertRaisesRegex(catalog.CatalogBuildError, message):
            catalog._validate_providers([provider], self.protocols)
        with self.assertRaises(catalog.CatalogBuildError):
            self._validate_provider_schema(provider)

    def test_conformance_check_client_version_is_written_as_its_registry_records_it(
        self,
    ) -> None:
        accepted = {
            "npm/openai": (
                "7.82.1",
                "1.0.0-rc.1",
                "1.0.0-beta",
                "1.0.0-0",
                "1.0.0-RC.1",
            ),
            "pypi/openai": (
                "3.76.1",
                "7",
                "1!2.0",
                "1.0.0rc1",
                "1.0a0",
                "2.0.0.post1",
                "1.0.dev2",
                "1.0rc1.post2.dev3+abc.5",
                "2.1.0+cu121",
                "1.0+0a",
            ),
        }
        # Ranges, tags and strings the registry would record differently: npm
        # strips v and drops build metadata, and PEP 440 writes 01.2 as 1.2.
        rejected = {
            "npm/openai": (
                "7",
                "7.82",
                "^7.0.0",
                "latest",
                "3.x",
                "v7.82.1",
                "01.2.3",
                "1.0.0-01",
                "1.2.3-",
                "2.0.0+build.5",
            ),
            "pypi/openai": (
                ">=3",
                "3.x",
                "1.latest",
                "1..2",
                "v1.0",
                "01.2",
                "1.02",
                "0!1.0",
                "1.0.0-rc.1",
                "1.0RC1",
                "1.0a01",
                "1.0-1",
                "1.0.post",
                "1.0+01",
                "1.0+ABC",
                "1.0+a-b",
            ),
        }
        for package, versions in accepted.items():
            for version in versions:
                with self.subTest(package=package, version=version):
                    self._assert_client_accepted(package, version)
        for package, versions in rejected.items():
            for version in versions:
                with self.subTest(package=package, version=version):
                    self._assert_client_rejected(package, version, "one exact version")

    def test_resource_schema_repeats_the_client_grammar(self) -> None:
        schema = catalog._load_json(catalog.RESOURCE_SCHEMA_PATH)
        client = schema["$defs"]["conformanceCheck"]["properties"]["client"]
        self.assertEqual(
            client["properties"]["package"]["pattern"],
            "^(?:"
            + "|".join(
                f"{key}/{registry.name.pattern}"
                for key, registry in CLIENT_REGISTRIES.items()
            )
            + ")$",
        )
        self.assertEqual(
            {
                branch["if"]["properties"]["package"]["pattern"]: branch["then"][
                    "properties"
                ]["version"]["pattern"]
                for branch in client["allOf"]
            },
            {
                f"^{key}/": f"^{registry.version.pattern}$"
                for key, registry in CLIENT_REGISTRIES.items()
            },
        )

    def test_conformance_check_client_package_is_named_as_its_registry_names_it(
        self,
    ) -> None:
        for package in ("npm/openai", "npm/@openai/codex", "pypi/openai-agents"):
            with self.subTest(package=package):
                version = "1.0.0" if package.startswith("npm/") else "1.0"
                self._assert_client_accepted(package, version)
        for package in (
            "openai",
            "npm/openai:latest",
            "pypi/openai@3",
            "pypi/openai/extra",
            "npm/@openai/codex/extra",
            "pypi/@openai/agents",
            "pypi/OpenAI",
            "pypi/open_ai",
            "cargo/serde",
        ):
            with self.subTest(package=package):
                self._assert_client_rejected(package, "1.0.0", "npm/@<scope>/<name>")

    def test_conformance_check_that_omits_a_field_is_rejected(self) -> None:
        for field in CLIENT_CHECK_FIELDS:
            with self.subTest(field=field):
                check = _client_check()
                del check[field]
                provider = self._provider_with_checks(check)
                with self.assertRaisesRegex(
                    catalog.CatalogBuildError, f"is missing {field}"
                ):
                    catalog._validate_providers([provider], self.protocols)
                with self.assertRaises(catalog.CatalogBuildError):
                    self._validate_provider_schema(provider)
        for field in ("package", "version"):
            with self.subTest(field=f"client.{field}"):
                check = _client_check()
                del check["client"][field]
                provider = self._provider_with_checks(check)
                with self.assertRaisesRegex(
                    catalog.CatalogBuildError, f"client is missing {field}"
                ):
                    catalog._validate_providers([provider], self.protocols)
                with self.assertRaises(catalog.CatalogBuildError):
                    self._validate_provider_schema(provider)

    def test_conformance_check_records_a_skipped_check_as_not_run(self) -> None:
        for obtained in ("passed", "skipped"):
            with self.subTest(obtained=obtained):
                provider = self._provider_with_checks(_client_check(obtained))
                with self.assertRaisesRegex(
                    catalog.CatalogBuildError, "a skipped check is not_run"
                ):
                    catalog._validate_providers([provider], self.protocols)
                with self.assertRaises(catalog.CatalogBuildError):
                    self._validate_provider_schema(provider)
        for obtained in ("not_run", "observed_live"):
            with self.subTest(obtained=obtained, fixture=True):
                check = _client_check(
                    obtained, fixture="providers/ollama-0.40.17-chat-text-out.json"
                )
                provider = self._provider_with_checks(check)
                with self.assertRaisesRegex(
                    catalog.CatalogBuildError, f"a check that was {obtained} has none"
                ):
                    catalog._validate_providers([provider], self.protocols)
                with self.assertRaises(catalog.CatalogBuildError):
                    self._validate_provider_schema(provider)

    def test_conformance_check_values_name_exactly_what_ran(self) -> None:
        unreplayed = _client_check()
        del unreplayed["fixture"]
        cases = {
            "abbreviated commit": (_client_check(router="3aae896"), "router must be"),
            "unsupported operation": (
                _client_check(operation="openai/responses@1#create"),
                "supported_operations",
            ),
            "stream as text": (_client_check(stream="yes"), "stream must be a boolean"),
            "replay without fixture": (unreplayed, "path under the protocol codec"),
            "fixture outside testdata": (
                _client_check(fixture="../../llmprotocol/policy.go"),
                "path under the protocol codec",
            ),
            "fixture that does not exist": (
                _client_check(fixture="providers/ollama-0.40.17-no-such-capture.sse"),
                "is not a protocol codec fixture",
            ),
            "golden case that does not exist": (
                _client_check(
                    fixture=(
                        "golden/capability/061-chat-openrouter-reasoning-details-"
                        "stream-in.json#no_such_case"
                    )
                ),
                "names a case the fixture lacks",
            ),
            "case on a single capture": (
                _client_check(
                    fixture="providers/ollama-0.40.17-chat-tool-call-stream.sse#first"
                ),
                "names a case the fixture lacks",
            ),
            "unknown field": (_client_check(result="passed"), "unknown fields: result"),
        }
        for name, (check, message) in cases.items():
            with self.subTest(name=name):
                provider = self._provider_with_checks(check)
                with self.assertRaisesRegex(catalog.CatalogBuildError, message):
                    catalog._validate_providers([provider], self.protocols)

        for checks, message in (
            ([], "at least one check"),
            ([_client_check(), _client_check()], "repeats an earlier check"),
        ):
            with self.subTest(message=message):
                provider = self._provider_with_checks(*checks)
                with self.assertRaisesRegex(catalog.CatalogBuildError, message):
                    catalog._validate_providers([provider], self.protocols)

    def test_ollama_and_openrouter_checks_reject_an_omitted_field(self) -> None:
        resources = catalog.SOURCE_ROOT / "resources"
        protocols = catalog._load_yaml(resources / "protocols.yaml")
        for name in ("ollama", "openrouter"):
            provider = catalog._load_yaml(resources / "providers" / f"{name}.yaml")
            catalog._validate_providers([provider], protocols)
            self.assertTrue(provider["conformance"]["checks"])
            for field in CLIENT_CHECK_FIELDS:
                with self.subTest(provider=name, field=field):
                    changed = copy.deepcopy(provider)
                    del changed["conformance"]["checks"][0][field]
                    with self.assertRaisesRegex(
                        catalog.CatalogBuildError, f"is missing {field}"
                    ):
                        catalog._validate_providers([changed], protocols)

    def test_ollama_and_openrouter_rows_are_replaced_once_a_check_runs(self) -> None:
        resources = catalog.SOURCE_ROOT / "resources"
        protocols = catalog._load_yaml(resources / "protocols.yaml")
        fixtures = {
            "ollama": "providers/ollama-0.40.17-chat-tool-call-stream.sse",
            "openrouter": (
                "golden/capability/061-chat-openrouter-reasoning-details-stream-in"
                ".json#openrouter_gemini_recorded_tool_turn"
            ),
        }
        for name, fixture in fixtures.items():
            provider = catalog._load_yaml(resources / "providers" / f"{name}.yaml")
            checks = provider["conformance"]["checks"]
            index = next(
                index
                for index, check in enumerate(checks)
                if check["stream"] and check["client"]["package"] == "pypi/openai"
            )
            replayed = {**checks[index], "obtained": "replayed", "fixture": fixture}
            with self.subTest(provider=name, row="added beside the not_run row"):
                changed = copy.deepcopy(provider)
                changed["conformance"]["checks"].append(replayed)
                with self.assertRaisesRegex(
                    catalog.CatalogBuildError,
                    rf"and providers\[0\]\.conformance\.checks\[{index}\] list the "
                    "same check",
                ):
                    catalog._validate_providers([changed], protocols)
            with self.subTest(provider=name, row="in place of the not_run row"):
                changed = copy.deepcopy(provider)
                changed["conformance"]["checks"][index] = replayed
                catalog._validate_providers([changed], protocols)

    def test_provider_catalog_model_protocol_must_be_supported(self) -> None:
        providers = {
            "example": {
                "protocols": ["openai/chat-completions@1"],
                "supported_operations": ["openai/chat-completions@1#create"],
                "models": [
                    {
                        "catalog": "example/model",
                        "relationship": "first_party",
                        "id": "native-model",
                        "protocols": ["openai/chat-completions@1"],
                    }
                ],
            }
        }
        models = {"example/model": {"kind": "physical", "lifecycle": "active"}}
        catalog._validate_provider_bindings(
            providers, models, {"openai/chat-completions@1"}
        )

    def test_physical_model_requires_a_provider_binding(self) -> None:
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "require at least one provider binding"
        ):
            catalog._validate_provider_bindings(
                {},
                {
                    "example/model": {
                        "kind": "physical",
                        "lifecycle": "active",
                    }
                },
                {"openai/chat-completions@1"},
            )

    def test_provider_model_id_kind_policy_is_closed(self) -> None:
        binding = {
            "catalog": "example/model",
            "relationship": "first_party",
            "id": "native-model",
            "protocols": ["openai/chat-completions@1"],
            "restrictions": {
                "provider_model_id_kind": "deployment_name",
                "catalog_model_name": "Example Model",
            },
        }
        providers = {
            "example": {
                "protocols": ["openai/chat-completions@1"],
                "supported_operations": ["openai/chat-completions@1#create"],
                "models": [binding],
            }
        }
        models = {"example/model": {"kind": "physical", "lifecycle": "active"}}
        catalog._validate_provider_bindings(
            providers, models, {"openai/chat-completions@1"}
        )

        binding["restrictions"]["provider_model_id_kind"] = "opaque_alias"
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "provider_model_id_kind is unsupported"
        ):
            catalog._validate_provider_bindings(
                providers, models, {"openai/chat-completions@1"}
            )

        binding["restrictions"] = {"provider_model_id_kind": "deployment_name"}
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "catalog_model_name must be a non-empty string"
        ):
            catalog._validate_provider_bindings(
                providers, models, {"openai/chat-completions@1"}
            )

    def test_provider_price_list_prices_a_model_id_without_a_card(self) -> None:
        protocols = {"openai/responses@1"}
        entry = {
            "id": "listed-only",
            "pricing": {"currency": "USD", "prompt_per_1m": 1.0},
            "verification": {
                "status": "claimed",
                "source": "https://example.com/pricing",
            },
        }
        provider = {
            "protocols": sorted(protocols),
            "supported_operations": ["openai/responses@1#create"],
            "models": [
                {
                    "catalog": "example/model",
                    "relationship": "first_party",
                    "id": "native-model",
                    "protocols": sorted(protocols),
                }
            ],
            "price_list": [entry],
        }
        providers = {"example": provider}
        models = {"example/model": {"kind": "physical", "lifecycle": "active"}}
        resources = catalog._load_json(catalog.RESOURCE_SCHEMA_PATH)
        price_list_schema = {
            **resources["$defs"]["providers"]["items"]["properties"]["price_list"],
            "$defs": resources["$defs"],
        }

        catalog._validate_schema([entry], price_list_schema, "price_list")
        catalog._validate_provider_bindings(providers, models, protocols)

        # A price list entry has no restrictions: nothing reads them.
        restricted = {
            **entry,
            "restrictions": {
                "long_context_pricing": {
                    "input_threshold_tokens": 272000,
                    "prompt_multiplier": 2.0,
                }
            },
        }
        with self.assertRaisesRegex(catalog.CatalogBuildError, "restrictions"):
            catalog._validate_schema([restricted], price_list_schema, "price_list")

        for change, message in (
            ({"id": "native-model"}, "duplicates a provider-native model identifier"),
            ({"pricing": {}}, "pricing must declare a rate"),
            ({"restrictions": restricted["restrictions"]}, "unknown fields"),
        ):
            with self.subTest(change=change):
                provider["price_list"] = [{**entry, **change}]
                with self.assertRaisesRegex(catalog.CatalogBuildError, message):
                    catalog._validate_provider_bindings(providers, models, protocols)

    def test_provider_model_api_restrictions_are_protocol_scoped(self) -> None:
        protocols = {
            "openai/chat-completions@1",
            "openai/responses@1",
        }
        binding = {
            "catalog": "example/model",
            "relationship": "first_party",
            "id": "native-model",
            "protocols": sorted(protocols),
            "restrictions": {
                "tools_protocols": ["openai/responses@1"],
                "long_context_pricing": {
                    "input_threshold_tokens": 272000,
                    "prompt_multiplier": 2.0,
                    "completion_multiplier": 1.5,
                },
                "unsupported_request_fields": {
                    "openai/chat-completions@1": ["temperature", "logprobs"],
                },
                "unsupported_include_values": ["message.output_text.logprobs"],
            },
        }
        providers = {
            "example": {
                "protocols": sorted(protocols),
                "supported_operations": [
                    f"{protocol}#create" for protocol in sorted(protocols)
                ],
                "models": [binding],
            }
        }
        models = {"example/model": {"kind": "physical", "lifecycle": "active"}}

        catalog._validate_provider_bindings(providers, models, protocols)

        binding["restrictions"]["tools_protocols"] = ["anthropic/messages@1"]
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "tools_protocols references an unbound protocol"
        ):
            catalog._validate_provider_bindings(providers, models, protocols)

        binding["restrictions"]["tools_protocols"] = ["openai/responses@1"]
        binding["restrictions"]["unsupported_request_fields"] = {
            "openai/responses@1": ["temperature", "temperature"]
        }
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "must be a non-empty unique list"
        ):
            catalog._validate_provider_bindings(providers, models, protocols)

        binding["restrictions"]["unsupported_request_fields"] = {
            "openai/responses@1": ["reasoning.effort"]
        }
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "must be a JSON field name"
        ):
            catalog._validate_provider_bindings(providers, models, protocols)

        binding["restrictions"]["unsupported_request_fields"] = {
            "openai/responses@1": ["temperature"]
        }
        binding["restrictions"]["long_context_pricing"] = {
            "input_threshold_tokens": 0,
            "prompt_multiplier": 2.0,
        }
        with self.assertRaisesRegex(
            catalog.CatalogBuildError,
            "input_threshold_tokens must be a positive integer",
        ):
            catalog._validate_provider_bindings(providers, models, protocols)

        binding["restrictions"]["long_context_pricing"] = {
            "input_threshold_tokens": 272000,
            "prompt_multiplier": float("inf"),
        }
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "prompt_multiplier must be positive"
        ):
            catalog._validate_provider_bindings(providers, models, protocols)

        binding["restrictions"]["long_context_pricing"] = {
            "input_threshold_tokens": 272000,
            "prompt_multiplier": 2.0,
        }
        binding["restrictions"]["unsupported_include_values"] = [
            "message.output_text.logprobs",
            "message.output_text.logprobs",
        ]
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "must be a non-empty unique list"
        ):
            catalog._validate_provider_bindings(providers, models, protocols)

        binding["restrictions"]["unsupported_include_values"] = [
            "message[0].output_text"
        ]
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "must be a dotted JSON field path"
        ):
            catalog._validate_provider_bindings(providers, models, protocols)

    def test_provider_reasoning_efforts_can_be_narrowed_by_protocol(self) -> None:
        protocols = {
            "openai/chat-completions@1",
            "openai/responses@1",
        }
        binding = {
            "catalog": "example/model",
            "relationship": "first_party",
            "id": "native-model",
            "protocols": sorted(protocols),
            "reasoning_efforts": ["low", "max"],
            "reasoning_efforts_by_protocol": {
                "openai/chat-completions@1": ["low"],
            },
        }
        providers = {
            "example": {
                "protocols": sorted(protocols),
                "supported_operations": [
                    f"{protocol}#create" for protocol in sorted(protocols)
                ],
                "reasoning_transport": "top_level_effort",
                "models": [binding],
            }
        }
        models = {
            "example/model": {
                "kind": "physical",
                "lifecycle": "active",
                "reasoning_family": "example",
            }
        }
        families = {
            "example": {
                "type": "reasoning_effort",
                "parameter": "reasoning_effort",
                "levels": ["low", "max"],
                "modes": ["enabled"],
                "default_mode": "enabled",
            }
        }

        catalog._validate_provider_bindings(providers, models, protocols, families)

        binding["reasoning_efforts_by_protocol"] = {"anthropic/messages@1": ["low"]}
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "references an unbound protocol"
        ):
            catalog._validate_provider_bindings(providers, models, protocols, families)

        binding["reasoning_efforts_by_protocol"] = {
            "openai/chat-completions@1": ["medium"]
        }
        with self.assertRaisesRegex(
            catalog.CatalogBuildError,
            "must narrow the provider reasoning_efforts",
        ):
            catalog._validate_provider_bindings(providers, models, protocols, families)

        del binding["reasoning_efforts"]
        with self.assertRaisesRegex(
            catalog.CatalogBuildError,
            "requires reasoning_efforts",
        ):
            catalog._validate_provider_bindings(providers, models, protocols, families)

    def test_provider_binding_relationship_is_required_and_closed(self) -> None:
        binding = {
            "catalog": "example/model",
            "relationship": "first_party",
            "id": "native-model",
            "protocols": ["openai/chat-completions@1"],
        }
        providers = {
            "example": {
                "protocols": ["openai/chat-completions@1"],
                "supported_operations": ["openai/chat-completions@1#create"],
                "models": [binding],
            }
        }
        models = {"example/model": {"kind": "physical", "lifecycle": "active"}}

        catalog._validate_provider_bindings(
            providers, models, {"openai/chat-completions@1"}
        )
        del binding["relationship"]
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "relationship must be a non-empty string"
        ):
            catalog._validate_provider_bindings(
                providers, models, {"openai/chat-completions@1"}
            )
        binding["relationship"] = "brokered"
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "relationship is unsupported"
        ):
            catalog._validate_provider_bindings(
                providers, models, {"openai/chat-completions@1"}
            )

    def test_available_evaluation_metric_is_unambiguous(self) -> None:
        records = [
            {
                "id": f"example/run-{index}@1.0.0",
                "model": "example/model",
                "benchmark": "example/bench@1.0.0",
                "benchmark_profile": "standard",
                "reasoning_effort": "default",
                "subject": {},
                "metrics": {"score": value},
                "status": "available",
                "observed_at": "2026-09-06",
                "evidence": {
                    "provenance": "operator",
                    "verification": "claimed",
                    "redistributable": True,
                },
            }
            for index, value in enumerate((0.7, 0.8), start=1)
        ]
        metrics = {
            "example/bench@1.0.0#score": {
                "range": [0, 1],
                "direction": "higher_is_better",
                "profiles": {"standard"},
            }
        }
        with self.assertRaisesRegex(
            catalog.CatalogBuildError, "one available value is allowed"
        ):
            catalog._validate_evaluations(
                records,
                {"example/model": {"id": "example/model"}},
                {},
                metrics,
            )

    def test_benchmark_scoped_subject_keys_are_rejected_elsewhere(self) -> None:
        metrics = {
            "example/bench@1.0.0#score": {
                "range": [0, 1],
                "direction": "higher_is_better",
                "profiles": {"standard"},
            }
        }
        for subject_key in (
            "hle_judge",
            "hle_mode",
            "terminal_harness",
            "swe_harness",
        ):
            with (
                self.subTest(subject_key=subject_key),
                self.assertRaisesRegex(
                    catalog.CatalogBuildError,
                    rf"subject\.{subject_key} is only valid for benchmark families",
                ),
            ):
                catalog._validate_evaluations(
                    [
                        {
                            "id": f"example/{subject_key}@1.0.0",
                            "model": "example/model",
                            "benchmark": "example/bench@1.0.0",
                            "benchmark_profile": "standard",
                            "reasoning_effort": "default",
                            "subject": {subject_key: "configured"},
                            "metrics": {"score": 0.8},
                            "status": "available",
                            "observed_at": "2026-09-06",
                            "evidence": {
                                "provenance": "operator",
                                "verification": "claimed",
                                "redistributable": True,
                            },
                        }
                    ],
                    {"example/model": {"id": "example/model"}},
                    {},
                    metrics,
                )

    def test_benchmark_scoped_subject_keys_accept_their_benchmark_family(
        self,
    ) -> None:
        allowed = {
            "hle_judge": "cais/humanitys-last-exam@1.0.0",
            "hle_mode": "cais/humanitys-last-exam-verified@1.0.0",
            "terminal_harness": "harbor/terminal-bench@2.1.0",
            "swe_harness": "swe-bench/verified@1.0.0",
        }
        for subject_key, benchmark in allowed.items():
            with self.subTest(subject_key=subject_key, benchmark=benchmark):
                catalog._validate_evaluations(
                    [
                        {
                            "id": f"example/{subject_key}@1.0.0",
                            "model": "example/model",
                            "benchmark": benchmark,
                            "benchmark_profile": "standard",
                            "reasoning_effort": "default",
                            "subject": {subject_key: "configured"},
                            "metrics": {"score": 0.8},
                            "status": "available",
                            "observed_at": "2026-09-06",
                            "evidence": {
                                "provenance": "operator",
                                "verification": "claimed",
                                "redistributable": True,
                            },
                        }
                    ],
                    {"example/model": {"id": "example/model"}},
                    {},
                    {
                        f"{benchmark}#score": {
                            "range": [0, 1],
                            "direction": "higher_is_better",
                            "profiles": {"standard"},
                        }
                    },
                )

    def test_available_evaluation_requires_calendar_anchor(self) -> None:
        record = {
            "id": "example/run@1.0.0",
            "model": "example/model",
            "benchmark": "example/bench@1.0.0",
            "benchmark_profile": "standard",
            "reasoning_effort": "default",
            "subject": {},
            "metrics": {"score": 0.8},
            "status": "available",
            "evidence": {
                "provenance": "operator",
                "verification": "claimed",
                "redistributable": True,
            },
        }
        models = {"example/model": {"id": "example/model"}}
        metrics = {
            "example/bench@1.0.0#score": {
                "range": [0, 1],
                "direction": "higher_is_better",
                "profiles": {"standard"},
            }
        }
        with self.assertRaisesRegex(
            catalog.CatalogBuildError,
            "must define measured_at or observed_at",
        ):
            catalog._validate_evaluations([record], models, {}, metrics)

        record["observed_at"] = "2026-09-06"
        catalog._validate_evaluations([record], models, {}, metrics)
        record["observed_at"] = "2026-09-31"
        with self.assertRaisesRegex(
            catalog.CatalogBuildError,
            "observed_at must use YYYY-MM-DD",
        ):
            catalog._validate_evaluations([record], models, {}, metrics)

    def test_missing_index_components_remain_unavailable(self) -> None:
        resources = {
            "models": [{"id": "example/model", "kind": "physical"}],
            "reasoning_families": [],
            "benchmarks": [
                {
                    "id": "example/bench@1.0.0",
                    "domain": "reasoning",
                    "default_profile": "standard",
                    "profiles": [{"id": "standard"}],
                    "metrics": [{"id": "score"}],
                }
            ],
            "evaluations": [],
            "indices": [
                {
                    "id": "example/index@1.0.0",
                    "scale": [0, 100],
                    "missing": {"policy": "require_all"},
                    "components": [
                        {
                            "benchmark": "example/bench@1.0.0",
                            "metric": "score",
                            "benchmark_profile": "standard",
                            "weight": 1.0,
                            "normalization": {"type": "identity"},
                        }
                    ],
                }
            ],
        }
        self.assertEqual(
            catalog._index_results(resources),
            [
                {
                    "model": "example/model",
                    "reasoning_effort": "default",
                    "index": "example/index@1.0.0",
                    "status": "missing",
                    "score": None,
                    "coverage": 0.0,
                    "components": [
                        {
                            "benchmark": "example/bench@1.0.0",
                            "metric": "score",
                            "benchmark_profile": "standard",
                            "weight": 1.0,
                            "status": "missing",
                            "value": None,
                            "normalized": None,
                        }
                    ],
                    "provenance": [],
                }
            ],
        )

    def test_partial_index_components_remain_unscored(self) -> None:
        resources = {
            "models": [{"id": "example/model", "kind": "physical"}],
            "reasoning_families": [],
            "benchmarks": [
                {
                    "id": "example/one@1.0.0",
                    "domain": "reasoning",
                    "default_profile": "standard",
                    "profiles": [{"id": "standard"}],
                    "metrics": [{"id": "score"}],
                },
                {
                    "id": "example/two@1.0.0",
                    "domain": "reasoning",
                    "default_profile": "standard",
                    "profiles": [{"id": "standard"}],
                    "metrics": [{"id": "score"}],
                },
            ],
            "evaluations": [
                {
                    "id": "example/run@1.0.0",
                    "model": "example/model",
                    "benchmark": "example/one@1.0.0",
                    "benchmark_profile": "standard",
                    "reasoning_effort": "default",
                    "status": "available",
                    "metrics": {"score": 0.8},
                    "evidence": {"provenance": "operator"},
                }
            ],
            "indices": [
                {
                    "id": "example/index@1.0.0",
                    "scale": [0, 100],
                    "missing": {"policy": "require_all"},
                    "components": [
                        {
                            "benchmark": "example/one@1.0.0",
                            "metric": "score",
                            "benchmark_profile": "standard",
                            "weight": 0.5,
                            "normalization": {"type": "identity"},
                        },
                        {
                            "benchmark": "example/two@1.0.0",
                            "metric": "score",
                            "benchmark_profile": "standard",
                            "weight": 0.5,
                            "normalization": {"type": "identity"},
                        },
                    ],
                }
            ],
        }

        result = catalog._index_results(resources)[0]
        self.assertEqual(result["status"], "partial")
        self.assertIsNone(result["score"])
        self.assertEqual(result["coverage"], 0.5)


if __name__ == "__main__":
    unittest.main()

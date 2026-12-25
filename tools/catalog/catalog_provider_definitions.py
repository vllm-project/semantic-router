"""Validation for repository-authored provider definitions."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, NamedTuple

from catalog_common import ASCII_DELETE, ASCII_SPACE, SLUG, CatalogBuildError
from catalog_common import mapping as _mapping
from catalog_common import nonempty_string as _nonempty_string
from catalog_common import reject_unknown as _reject_unknown
from catalog_common import sequence as _sequence
from catalog_common import validate_https_url as _validate_https_url

# A replayed conformance check names one of the protocol codec's fixtures.
CODEC_FIXTURE_ROOT = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "semantic-router"
    / "pkg"
    / "protocolcodec"
    / "testdata"
)
CONFORMANCE_CHECK_FIELDS = (
    "router",
    "client",
    "backend",
    "operation",
    "stream",
    "obtained",
)
CONFORMANCE_CHECK_OBTAINED = ("replayed", "observed_live", "not_run")
ROUTER_DIGEST = re.compile(r"[0-9a-f]{40}|sha256:[0-9a-f]{64}")


class ClientRegistry(NamedTuple):
    """How one package registry names a client and writes one exact release."""

    name: re.Pattern[str]
    version: re.Pattern[str]
    version_rule: str


NUMBER = r"(?:0|[1-9][0-9]*)"
SEMVER_IDENTIFIER = rf"(?:{NUMBER}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
PEP440_LOCAL_SEGMENT = rf"(?:{NUMBER}|[a-z0-9]*[a-z][a-z0-9]*)"
# A client package is <registry>/<name>, and its version is the one string the
# registry records for that release: npm's semver form without the build
# metadata npm drops (npm reads 7 or 7.82 as a range), or the PEP 440 normal
# form, which has no leading zeros. The generator also runs in the CLI's
# isolated build, which declares no semver or PEP 440 library, so these grammars
# decide it, and the resource schema repeats them.
CLIENT_REGISTRIES = {
    "npm": ClientRegistry(
        name=re.compile(r"(?:@[a-z0-9~-][a-z0-9._~-]*/)?[a-z0-9~-][a-z0-9._~-]*"),
        version=re.compile(
            rf"{NUMBER}\.{NUMBER}\.{NUMBER}"
            rf"(?:-{SEMVER_IDENTIFIER}(?:\.{SEMVER_IDENTIFIER})*)?"
        ),
        version_rule="npm's semver form without build metadata, such as 7.82.1",
    ),
    "pypi": ClientRegistry(
        name=re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*"),
        version=re.compile(
            rf"(?:[1-9][0-9]*!)?{NUMBER}(?:\.{NUMBER})*(?:(?:a|b|rc){NUMBER})?"
            rf"(?:\.post{NUMBER})?(?:\.dev{NUMBER})?"
            rf"(?:\+{PEP440_LOCAL_SEGMENT}(?:\.{PEP440_LOCAL_SEGMENT})*)?"
        ),
        version_rule="the PEP 440 normal form, such as 3.76.1 or 1!2.0",
    ),
}
# A fixture file, or one named case of a golden file after #.
CODEC_FIXTURE = re.compile(
    r"(?P<path>[a-z0-9][a-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)+)"
    r"(?:#(?P<case>[A-Za-z0-9][A-Za-z0-9._-]*))?"
)

PROVIDER_FIELDS = {
    "id",
    "display_name",
    "description",
    "category",
    "support_tier",
    "default_base_url",
    "protocols",
    "default_protocol",
    "supported_operations",
    "path_overrides",
    "operation_overrides",
    "default_headers",
    "reasoning_transport",
    "api_version_query",
    "auth",
    "presentation",
    "conformance",
    "models",
    "price_list",
}


def validate_providers(
    items: list[dict[str, Any]], protocol_definitions: list[dict[str, Any]]
) -> None:
    """Validate provider identities and their protocol-level runtime contract."""

    protocol_ids = {protocol["id"] for protocol in protocol_definitions}
    for index, item in enumerate(items):
        path = f"providers[{index}]"
        protocols = _validate_provider_identity(item, path, protocol_ids)
        auth = _validate_provider_auth(item, path)
        validate_provider_presentation(item, path, allow_featured=True)
        _validate_provider_operations(item, path, protocols, protocol_definitions)
        _validate_provider_conformance(item, path)
        _validate_provider_headers(item, path, auth)


def _validate_provider_identity(
    item: dict[str, Any], path: str, protocol_ids: set[str]
) -> list[str]:
    _reject_unknown(item, PROVIDER_FIELDS, path)
    identity = _nonempty_string(item.get("id"), f"{path}.id")
    if not SLUG.fullmatch(identity):
        raise CatalogBuildError(f"{path}.id must be a lowercase slug")
    if item.get("category") not in {"start_here", "model_api", "private_runtime"}:
        raise CatalogBuildError(f"{path}.category is unsupported")
    if item.get("support_tier") not in {"native", "compatible", "runtime"}:
        raise CatalogBuildError(f"{path}.support_tier is unsupported")
    protocols = _sequence(item.get("protocols"), f"{path}.protocols")
    if not protocols or any(protocol not in protocol_ids for protocol in protocols):
        raise CatalogBuildError(f"{path}.protocols references an unknown protocol")
    if item.get("default_protocol") not in protocols:
        raise CatalogBuildError(f"{path}.default_protocol must be listed in protocols")
    if item.get("reasoning_transport", "chat_template_kwargs") not in {
        "chat_template_kwargs",
        "top_level_effort",
        "top_level_boolean",
        "top_level_effort_template_switch",
        "top_level_effort_boolean_switch",
        "reasoning_object",
        "thinking_object",
        "thinking_object_effort",
        "output_config_effort",
        "deepseek_thinking",
    }:
        raise CatalogBuildError(f"{path}.reasoning_transport is unsupported")
    default_base_url = item.get("default_base_url")
    if default_base_url is not None:
        _validate_https_url(
            default_base_url,
            f"{path}.default_base_url",
            allow_fragment=False,
        )
    return protocols


def _validate_provider_auth(item: dict[str, Any], path: str) -> dict[str, Any]:
    auth = _mapping(item.get("auth"), f"{path}.auth")
    _reject_unknown(
        auth, {"strategy", "header", "prefix", "injected_header"}, f"{path}.auth"
    )
    if auth.get("strategy") not in {"none", "bearer", "api_key_header"}:
        raise CatalogBuildError(f"{path}.auth.strategy is unsupported")
    return auth


def validate_provider_presentation(
    item: dict[str, Any], path: str, *, allow_featured: bool = False
) -> None:
    """Validate shared provider/model presentation metadata."""

    presentation = _mapping(item.get("presentation"), f"{path}.presentation")
    allowed_fields = {"logo", "monogram", "monochrome"}
    if allow_featured:
        allowed_fields.add("featured")
    _reject_unknown(presentation, allowed_fields, f"{path}.presentation")
    if "featured" in presentation and not isinstance(presentation["featured"], bool):
        raise CatalogBuildError(f"{path}.presentation.featured must be a boolean")
    logo = _nonempty_string(presentation.get("logo"), f"{path}.presentation.logo")
    if not logo.startswith(("package:", "public:", "url:")) and logo != "monogram":
        raise CatalogBuildError(f"{path}.presentation.logo has an unsupported source")
    if logo.startswith("url:") and not logo.startswith("url:https://"):
        raise CatalogBuildError(
            f"{path}.presentation.logo external URLs must use HTTPS"
        )
    if logo.startswith("url:"):
        _validate_https_url(logo.removeprefix("url:"), f"{path}.presentation.logo")


def _validate_provider_conformance(item: dict[str, Any], path: str) -> None:
    conformance = _mapping(item.get("conformance"), f"{path}.conformance")
    _reject_unknown(
        conformance, {"status", "verified_at", "checks"}, f"{path}.conformance"
    )
    status = conformance.get("status")
    if status not in {"unverified", "fixture_verified", "live_verified"}:
        raise CatalogBuildError(f"{path}.conformance.status is unsupported")
    if status != "unverified" and not conformance.get("verified_at"):
        raise CatalogBuildError(f"{path}.conformance.verified_at is required")
    if "checks" in conformance:
        _validate_conformance_checks(
            _sequence(conformance["checks"], f"{path}.conformance.checks"),
            item["supported_operations"],
            f"{path}.conformance.checks",
        )


def _validate_conformance_checks(
    checks: list[Any], supported_operations: list[str], path: str
) -> None:
    """Reject a row that leaves out a field, claims a result it did not obtain,
    or says not run beside another row for the same check."""

    if not checks:
        raise CatalogBuildError(f"{path} must list at least one check")
    rows: set[tuple[Any, ...]] = set()
    first_rows: dict[tuple[Any, ...], tuple[int, str]] = {}
    for index, value in enumerate(checks):
        label = f"{path}[{index}]"
        check = _mapping(value, label)
        _reject_unknown(check, {*CONFORMANCE_CHECK_FIELDS, "fixture"}, label)
        missing = [field for field in CONFORMANCE_CHECK_FIELDS if field not in check]
        if missing:
            raise CatalogBuildError(f"{label} is missing {', '.join(missing)}")
        router = check["router"]
        if not isinstance(router, str) or not ROUTER_DIGEST.fullmatch(router):
            raise CatalogBuildError(
                f"{label}.router must be the Router's 40-hex source commit "
                "or a sha256: artifact digest"
            )
        package, version = _conformance_check_client(check["client"], label)
        backend = _nonempty_string(check["backend"], f"{label}.backend")
        operation = check["operation"]
        if operation not in supported_operations:
            raise CatalogBuildError(
                f"{label}.operation must be one of the provider's supported_operations"
            )
        if not isinstance(check["stream"], bool):
            raise CatalogBuildError(f"{label}.stream must be a boolean")
        obtained = check["obtained"]
        if obtained not in CONFORMANCE_CHECK_OBTAINED:
            raise CatalogBuildError(
                f"{label}.obtained must be replayed, observed_live or not_run; "
                "a skipped check is not_run"
            )
        fixture = check.get("fixture")
        if obtained == "replayed":
            _validate_codec_fixture(fixture, f"{label}.fixture")
        elif fixture is not None:
            raise CatalogBuildError(
                f"{label}.fixture names a replayed capture; a check that was "
                f"{obtained} has none"
            )
        check_id = (router, package, version, backend, operation, check["stream"])
        row = (*check_id, obtained, fixture)
        if row in rows:
            raise CatalogBuildError(f"{label} repeats an earlier check")
        rows.add(row)
        # A check can be replayed from several fixtures and observed live as
        # well, but a not_run row says it has no result, so it stands alone.
        first, first_obtained = first_rows.setdefault(check_id, (index, obtained))
        if first != index and "not_run" in (first_obtained, obtained):
            raise CatalogBuildError(
                f"{label} and {path}[{first}] list the same check, but a not_run "
                "row must be the only row for its check"
            )


def _conformance_check_client(value: Any, label: str) -> tuple[str, str]:
    client = _mapping(value, f"{label}.client")
    _reject_unknown(client, {"package", "version"}, f"{label}.client")
    missing = [field for field in ("package", "version") if field not in client]
    if missing:
        raise CatalogBuildError(f"{label}.client is missing {', '.join(missing)}")
    package, version = client["package"], client["version"]
    registry_id, _, name = (
        package.partition("/") if isinstance(package, str) else ("", "", "")
    )
    registry = CLIENT_REGISTRIES.get(registry_id)
    if registry is None or not registry.name.fullmatch(name):
        raise CatalogBuildError(
            f"{label}.client.package must be npm/<name>, npm/@<scope>/<name> or "
            "pypi/<name>, named as that registry names it"
        )
    if not isinstance(version, str) or not registry.version.fullmatch(version):
        raise CatalogBuildError(
            f"{label}.client.version must be one exact version in "
            f"{registry.version_rule}"
        )
    return package, version


def _validate_codec_fixture(value: Any, label: str) -> None:
    match = CODEC_FIXTURE.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise CatalogBuildError(
            f"{label} must be a path under the protocol codec testdata, "
            "such as providers/<capture>, with #<case> for one golden case"
        )
    path = CODEC_FIXTURE_ROOT / match["path"]
    if not path.is_file():
        raise CatalogBuildError(f"{label} is not a protocol codec fixture: {value}")
    if match["case"] is not None and match["case"] not in _golden_case_names(path):
        raise CatalogBuildError(f"{label} names a case the fixture lacks: {value}")


def _golden_case_names(path: Path) -> set[Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return set()
    cases = document.get("cases") if isinstance(document, dict) else None
    if not isinstance(cases, list):
        return set()
    return {case.get("name") for case in cases if isinstance(case, dict)}


def _validate_provider_operations(
    item: dict[str, Any],
    path: str,
    protocols: list[str],
    protocol_definitions: list[dict[str, Any]],
) -> None:
    overrides = item.get("path_overrides", {})
    if not isinstance(overrides, dict):
        raise CatalogBuildError(f"{path}.path_overrides must be a mapping")
    valid_operations = {
        f"{protocol['id']}#{operation['id']}"
        for protocol in protocol_definitions
        if protocol["id"] in protocols
        for operation in protocol["operations"]
    }
    supported = _sequence(
        item.get("supported_operations"), f"{path}.supported_operations"
    )
    if not supported or len(supported) != len(set(supported)):
        raise CatalogBuildError(
            f"{path}.supported_operations references an unknown or duplicate operation"
        )
    if any(operation not in valid_operations for operation in supported):
        raise CatalogBuildError(
            f"{path}.supported_operations references an unknown or duplicate operation"
        )
    missing_create = [
        protocol for protocol in protocols if f"{protocol}#create" not in supported
    ]
    if missing_create:
        raise CatalogBuildError(
            f"{path}.supported_operations must include create for: "
            f"{', '.join(missing_create)}"
        )
    if any(operation not in supported for operation in overrides):
        raise CatalogBuildError(
            f"{path}.path_overrides references an unknown operation"
        )
    for operation, override in overrides.items():
        if (
            not isinstance(override, str)
            or not override.startswith("/")
            or any(
                ord(character) <= ASCII_SPACE or ord(character) == ASCII_DELETE
                for character in override
            )
        ):
            raise CatalogBuildError(
                f"{path}.path_overrides[{operation!r}] must be an absolute path "
                "without whitespace or controls"
            )
    _validate_provider_operation_overrides(item, path, supported)


def _validate_provider_operation_overrides(
    item: dict[str, Any], path: str, supported: list[str]
) -> None:
    overrides = item.get("operation_overrides", {})
    if not isinstance(overrides, dict):
        raise CatalogBuildError(f"{path}.operation_overrides must be a mapping")
    if any(operation not in supported for operation in overrides):
        raise CatalogBuildError(
            f"{path}.operation_overrides references an unknown operation"
        )
    duplicate_operations: set[str] = (
        overrides.keys() & item.get("path_overrides", {}).keys()
    )
    if duplicate_operations:
        raise CatalogBuildError(
            f"{path} has operations in both path_overrides and operation_overrides: "
            f"{', '.join(sorted(duplicate_operations))}"
        )
    for operation, override in overrides.items():
        label = f"{path}.operation_overrides[{operation!r}]"
        if not isinstance(override, dict):
            raise CatalogBuildError(f"{label} must be a mapping")
        unknown = set(override) - {"path", "absolute_path", "suppress_api_version"}
        if unknown:
            raise CatalogBuildError(
                f"{label} has unknown fields: {', '.join(sorted(unknown))}"
            )
        override_path = override.get("path")
        if (
            not isinstance(override_path, str)
            or not override_path.startswith("/")
            or any(
                ord(character) <= ASCII_SPACE or ord(character) == ASCII_DELETE
                for character in override_path
            )
        ):
            raise CatalogBuildError(
                f"{label}.path must be an absolute path without whitespace or controls"
            )
        for flag in ("absolute_path", "suppress_api_version"):
            if flag in override and not isinstance(override[flag], bool):
                raise CatalogBuildError(f"{label}.{flag} must be a boolean")


def _validate_provider_headers(
    item: dict[str, Any], path: str, auth: dict[str, Any]
) -> None:
    headers = item.get("default_headers", {})
    if not isinstance(headers, dict):
        raise CatalogBuildError(f"{path}.default_headers must be a mapping")
    forbidden = {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        str(auth.get("header", "")).lower(),
    }
    seen: set[str] = set()
    for header, value in headers.items():
        _validate_provider_header(header, value, forbidden, path)
        normalized = str(header).lower()
        if normalized in seen:
            raise CatalogBuildError(
                f"{path}.default_headers contains a case-insensitive duplicate"
            )
        seen.add(normalized)


def _validate_provider_header(
    header: Any, value: Any, forbidden: set[str], path: str
) -> None:
    if not isinstance(header, str) or not re.fullmatch(
        r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", header
    ):
        raise CatalogBuildError(
            f"{path}.default_headers contains an invalid header name"
        )
    if header.lower() in forbidden:
        raise CatalogBuildError(
            f"{path}.default_headers cannot contain credential headers"
        )
    if (
        not isinstance(value, str)
        or not value.strip()
        or any(
            (ord(character) < ASCII_SPACE and character != "\t")
            or ord(character) == ASCII_DELETE
            for character in value
        )
    ):
        raise CatalogBuildError(
            f"{path}.default_headers contains an invalid header value"
        )

#!/usr/bin/env python3
"""Build what the recipes/ tree generates; nothing it writes is committed but recipe.dsl, judgment samples and the
docs' harness support table.

    python3 recipes/tools/build.py schema --out DIR      # one JSON Schema per layer, from taxonomy.yaml
    python3 recipes/tools/build.py facts --out FILE      # the decision models with their runtime facts
    python3 recipes/tools/build.py index --out FILE      # everything the site reads, in one JSON file
    python3 recipes/tools/build.py dsl [--check]         # each routing recipe's recipe.dsl, with its defaults
    python3 recipes/tools/build.py bundles [--out DIR]   # five-file bundles for recipe conformance
    python3 recipes/tools/build.py support-matrix [--check]   # the docs' harness support table
    python3 recipes/tools/build.py record SET --url URL --model ID --platform P   # a judgment set's sample answer

Facts come from the sources the Router and the runtime use, read the way the Supported models pages read them
(tools/docs/generate_model_pages.py), so no number is copied by hand.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import compose  # noqa: E402

REPO = compose.RECIPES_ROOT.parent
SR_DSL = REPO / "bin" / "sr-dsl"
STRING = {"type": "string", "minLength": 1}
ID = {"type": "string", "pattern": r"^[a-z][a-z0-9.-]*$"}
DATE = {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}
SEMVER = {"type": "string", "pattern": r"^\d+\.\d+\.\d+$"}
ENV_NAME = {"type": "string", "pattern": r"^[A-Z][A-Z0-9_]*$"}
DRAFT = "https://json-schema.org/draft/2020-12/schema"


def _obj(
    required: list[str], properties: dict[str, Any], extra: bool = False
) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": extra,
        "required": required,
        "properties": properties,
    }


def schemas(tree: compose.Recipes | None = None) -> dict[str, dict[str, Any]]:
    """The JSON Schema of each layer, with every vocabulary taken from taxonomy.yaml."""
    tax = (tree or compose.default()).taxonomy
    levels = [level["id"] for level in tax["levels"]]
    platforms = [p["id"] for p in tax["platforms"]]
    hardware = list(tax["hardware"])
    slot = {
        "type": "string",
        "pattern": "^(" + "|".join(levels) + r")(\.[1-9][0-9]*)?$",
    }
    effort = {"enum": tax["efforts"]}
    step = _obj(
        ["model"],
        {"model": slot, "effort": effort, "failover": {"type": "array", "items": slot}},
    )
    binding = {
        "type": "object",
        "additionalProperties": False,
        "oneOf": [
            {"required": ["start"]},
            {"required": ["ladder"]},
            {"required": ["pool"]},
        ],
        "properties": {
            "start": {"enum": levels},
            "effort": effort,
            "failover": {"type": "array", "items": slot},
            "ladder": {"const": True},
            "pool": ID,
        },
    }
    level_map = {
        "type": "object",
        "propertyNames": {"enum": levels},
        "additionalProperties": {"type": "array", "minItems": 1, "items": STRING},
    }
    pool_map = {
        "type": "object",
        "propertyNames": ID,
        "additionalProperties": {"type": "array", "minItems": 1, "items": STRING},
    }
    verification = {"enum": tax["verification"]}
    checks = [c["id"] for c in tax["support_checks"]]
    support_check = _obj(
        ["status"],
        {
            "status": {"enum": tax["support_statuses"]},
            "note": STRING,
            "evidence": _obj(
                [],
                {
                    "test": {"type": "string", "pattern": r"^[\w./-]+(::\S+)?$"},
                    "docs": {"type": "string", "pattern": "^https://"},
                    "versions": {"type": "array", "minItems": 1, "items": STRING},
                },
            ),
        },
    )
    question_types = {
        "type": "array",
        "items": {"enum": tax["question_types"]},
        "uniqueItems": True,
    }
    modalities = {
        "type": "array",
        "items": {"enum": tax["modalities"]},
        "uniqueItems": True,
    }

    def head(schema_id: str, title: str) -> dict[str, str]:
        return {
            "$schema": DRAFT,
            "$id": f"https://recipes.vllm-sr.ai/schema/{schema_id}.json",
            "title": title,
        }

    return {
        "routing-recipe": {
            **head("routing-recipe", "vLLM-SR routing recipe"),
            **_obj(
                [
                    "schema",
                    "id",
                    "title",
                    "summary",
                    "description",
                    "category",
                    "scenario",
                    "version",
                    "date_added",
                    "date_updated",
                    "license",
                    "authors",
                    "entrypoint",
                    "levels",
                    "packs",
                    "decision_model",
                    "ladder",
                    "bindings",
                    "router",
                    "recipe",
                ],
                {
                    "schema": {"const": "vllm-sr/routing-recipe/v1"},
                    "id": ID,
                    "title": STRING,
                    "previous_ids": {
                        "type": "array",
                        "minItems": 1,
                        "items": ID,
                        "uniqueItems": True,
                    },
                    "summary": STRING,
                    "description": STRING,
                    "category": {"enum": [c["id"] for c in tax["categories"]]},
                    "scenario": {"enum": [s["id"] for s in tax["scenarios"]]},
                    "tags": {"type": "array", "items": ID},
                    "version": SEMVER,
                    "date_added": DATE,
                    "date_updated": DATE,
                    "license": STRING,
                    "authors": {
                        "type": "array",
                        "minItems": 1,
                        "items": _obj(["name"], {"name": STRING}),
                    },
                    "entrypoint": {
                        "type": "string",
                        "pattern": r"^vllm-sr/[a-z0-9-]+$",
                    },
                    "levels": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"enum": levels},
                        "uniqueItems": True,
                    },
                    "packs": _obj(
                        ["default", "supported"],
                        {
                            "default": ID,
                            "supported": {"type": "array", "minItems": 1, "items": ID},
                        },
                    ),
                    "decision_model": _obj(
                        ["default", "judgment"],
                        {
                            "default": _obj(
                                ["cpu", "gpu"], {"cpu": STRING, "gpu": STRING}
                            ),
                            "judgment": ID,
                        },
                    ),
                    "ladder": {"type": "array", "minItems": 1, "items": step},
                    "failover": {"type": "object"},
                    "bindings": {"type": "object", "additionalProperties": binding},
                    "router": {"type": "object"},
                    "recipe": {"type": "object", "required": ["name", "decisions"]},
                },
            ),
        },
        "model-pack": {
            **head("model-pack", "vLLM-SR recommendation style (model pack)"),
            **_obj(
                [
                    "schema",
                    "id",
                    "title",
                    "summary",
                    "description",
                    "deployment",
                    "providers",
                    "models",
                    "levels",
                ],
                {
                    "schema": {"const": "vllm-sr/model-pack/v1"},
                    "id": ID,
                    "title": STRING,
                    "previous_ids": {
                        "type": "array",
                        "minItems": 1,
                        "items": ID,
                        "uniqueItems": True,
                    },
                    "summary": STRING,
                    "description": STRING,
                    "deployment": {"enum": [d["id"] for d in tax["deployments"]]},
                    "notes": {"type": "array", "items": STRING},
                    "providers": {
                        "type": "object",
                        "additionalProperties": _obj(
                            [], {"api_key_env": ENV_NAME, "base_url_env": ENV_NAME}
                        ),
                    },
                    "models": {
                        "type": "object",
                        "additionalProperties": _obj(
                            ["provider", "protocol"],
                            {
                                "provider": ID,
                                "protocol": {"enum": tax["protocols"]},
                                "hf_id": {
                                    "type": "string",
                                    "pattern": r"^[A-Za-z0-9][\w.-]*/[\w.-]+$",
                                },
                                "port": {
                                    "type": "integer",
                                    "minimum": 1,
                                    "maximum": 65535,
                                },
                                "endpoint_env": ENV_NAME,
                                "local": {"type": "boolean"},
                            },
                        ),
                    },
                    "levels": level_map,
                    "pools": pool_map,
                    "recipes": {
                        "type": "object",
                        "additionalProperties": _obj(
                            [], {"levels": level_map, "pools": pool_map}
                        ),
                    },
                },
            ),
        },
        "decision-model": {
            **head("decision-model", "vLLM-SR decision model (Engine-mode recipe)"),
            **_obj(
                ["provider", "meta", "model", "serving", "variants"],
                {
                    "provider": _obj(
                        ["id", "name", "logo", "homepage"],
                        {
                            "id": ID,
                            "name": STRING,
                            "logo": {
                                "type": "string",
                                "pattern": r"^[\w.-]+(/[\w.-]+)*\.(svg|png)$",
                            },
                            "homepage": {"type": "string", "pattern": "^https://"},
                        },
                    ),
                    "meta": _obj(
                        [
                            "title",
                            "slug",
                            "provider",
                            "description",
                            "date_added",
                            "date_updated",
                            "tasks",
                            "hardware",
                        ],
                        {
                            "title": STRING,
                            "slug": ID,
                            "provider": STRING,
                            "description": STRING,
                            "date_added": DATE,
                            "date_updated": DATE,
                            "tasks": {"type": "array", "items": {"const": "decision"}},
                            "hardware": _obj(
                                platforms, dict.fromkeys(platforms, verification)
                            ),
                        },
                    ),
                    "model": _obj(
                        ["model_id", "family", "install"],
                        {
                            "model_id": {
                                "type": "string",
                                "pattern": r"^[\w.-]+/[\w.-]+$",
                            },
                            "family": {
                                "enum": [
                                    f["id"] for f in tax["decision_model_families"]
                                ]
                            },
                            "install": {"type": "object"},
                        },
                    ),
                    "serving": _obj(
                        [],
                        {
                            p: _obj(
                                ["args"],
                                {
                                    "args": {"type": "array", "items": STRING},
                                    "device": STRING,
                                    "replicas": {"type": "boolean"},
                                    "validated_on": {
                                        "type": "array",
                                        "items": {"enum": hardware},
                                    },
                                },
                            )
                            for p in platforms
                        },
                    ),
                    "variants": {"type": "object", "required": ["default"]},
                    "records": {
                        "type": "array",
                        "items": _obj(
                            ["source"],
                            {
                                "source": STRING,
                                "title": STRING,
                                "platforms": {
                                    "type": "array",
                                    "items": {"enum": platforms},
                                    "uniqueItems": True,
                                },
                                "hardware": {
                                    "type": "array",
                                    "items": {"enum": hardware},
                                    "uniqueItems": True,
                                },
                            },
                        ),
                    },
                },
            ),
        },
        "judgment-set": {
            **head("judgment-set", "vLLM-SR System One judgment set"),
            **_obj(
                ["schema", "id", "title", "summary", "requires", "request"],
                {
                    "schema": {"const": "vllm-sr/judgment-set/v1"},
                    "id": ID,
                    "title": STRING,
                    "summary": STRING,
                    "description": STRING,
                    "requires": _obj(
                        ["question_types", "modalities"],
                        {
                            "question_types": question_types,
                            "modalities": modalities,
                            "spans": {"type": "boolean"},
                        },
                    ),
                    "request": {"type": "object", "required": ["questions"]},
                    "sample": {"type": "object"},
                },
            ),
        },
        "harness": {
            **head("harness", "vLLM-SR harness"),
            **_obj(
                ["schema", "id", "router_id", "title", "protocol", "docs", "support"],
                {
                    "schema": {"const": "vllm-sr/harness/v1"},
                    "id": ID,
                    "router_id": {"enum": [*tax["router_harnesses"], None]},
                    "title": STRING,
                    "name": STRING,
                    "vendor": STRING,
                    "homepage": {"type": "string", "pattern": "^https://"},
                    "protocol": {"enum": tax["protocols"]},
                    "identity": STRING,
                    "connect": {"type": "object", "required": ["command"]},
                    "manual": {"type": "object"},
                    "router": {"type": "object"},
                    "docs": {"type": "string", "pattern": "^https://"},
                    "verified_with": {"type": "array", "items": STRING},
                    "support": _obj(
                        ["checks"],
                        {"checks": _obj(checks, dict.fromkeys(checks, support_check))},
                    ),
                },
            ),
        },
    }


def facts(tree: compose.Recipes | None = None) -> dict[str, dict[str, Any]]:
    """Each decision model's facts from the runtime catalogs, by slug."""
    tree = tree or compose.default()
    sys.path.insert(0, str(REPO / "tools" / "docs"))
    import generate_model_pages as pages  # noqa: PLC0415 - after the path insert

    by_repo = {m.repo: m for m in pages.load_models()}
    out = {}
    for slug, doc in tree.decision_models.items():
        model = by_repo.get(doc["model"]["model_id"])
        if model is None:
            raise compose.RecipeError(
                f"decision model {slug!r} is not in the runtime catalog"
            )
        classes = sorted(
            {key.partition("@")[0].split(":")[0] for key in model.references}
        )
        out[slug] = {
            "model_id": model.repo,
            "revision": model.revision,
            "parameters": model.parameters,
            "backbone": model.backbone,
            "device_memory_gib": model.memory,
            "question_types": list(model.question_types),
            "modalities": list(model.modalities),
            "spans": list(model.span_heads),
            "reference_device_classes": classes,
            "docs_page": f"model-runtime/supported-models/{model.family_dir}/{model.page}",
        }
    return out


def _changelog(path: Path) -> list[dict[str, Any]]:
    entries, current = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^## (\d+\.\d+\.\d+) - (\d{4}-\d{2}-\d{2})$", line)
        if match:
            current = {"version": match.group(1), "date": match.group(2), "changes": []}
            entries.append(current)
        elif current is not None and line.startswith("- "):
            current["changes"].append(line[2:].strip())
        elif current is not None and line.startswith("  ") and current["changes"]:
            current["changes"][-1] += " " + line.strip()
    return entries


def _first_paragraph(readme: Path) -> str:
    text = readme.read_text(encoding="utf-8")
    body = text.split("## Overview", 1)[-1].strip().split("\n\n", 1)[0]
    return " ".join(body.split())


def index(tree: compose.Recipes | None = None) -> dict[str, Any]:
    """Everything the site reads: the taxonomy, every layer, each recipe's card text and changelog, the facts."""
    tree = tree or compose.default()
    root = tree.root
    routing = []
    for rid, recipe in tree.routing.items():
        header = {
            k: v
            for k, v in recipe.items()
            if k not in ("ladder", "bindings", "router", "recipe", "failover")
        }
        directory = root / "routing" / rid
        header["card"] = _first_paragraph(directory / "README.md")
        header["changelog"] = _changelog(directory / "CHANGELOG.md")
        header["decisions"] = len(recipe["recipe"]["decisions"])
        routing.append(header)
    judgments = [
        compose._load(p) for p in sorted((root / "judgments").glob("*/judgment.yaml"))
    ]
    providers: dict[str, dict[str, Any]] = {}
    for doc in tree.decision_models.values():
        provider = providers.setdefault(
            doc["provider"]["id"], {**doc["provider"], "families": [], "models": 0}
        )
        provider["models"] += 1
        if doc["model"]["family"] not in provider["families"]:
            provider["families"].append(doc["model"]["family"])
    return {
        "schema": "vllm-sr/recipes-index/v1",
        "taxonomy": tree.taxonomy,
        "routing": routing,
        "styles": list(tree.styles.values()),
        "providers": list(providers.values()),
        "decision_models": [
            {**doc, "facts": f}
            for doc, f in zip(
                tree.decision_models.values(), facts(tree).values(), strict=True
            )
        ],
        "judgments": judgments,
        "harnesses": [
            {**doc, "level": tree.support_level(hid)}
            for hid, doc in tree.harnesses.items()
        ],
    }


def decompile(config: dict[str, Any], workdir: Path, sr_dsl: Path) -> str:
    """The Router's own DSL for a config, by sr-dsl decompile."""
    workdir.mkdir(parents=True, exist_ok=True)
    source, target = workdir / "config.yaml", workdir / "recipe.dsl"
    source.write_text(compose.render(config), encoding="utf-8")
    run = subprocess.run(
        [str(sr_dsl), "decompile", "-o", str(target), str(source)],
        capture_output=True,
        text=True,
        check=False,
    )
    if run.returncode != 0:
        raise compose.RecipeError(
            f"sr-dsl decompile {source}: {(run.stderr or run.stdout).strip()}"
        )
    return target.read_text(encoding="utf-8")


def dsl(tree: compose.Recipes, sr_dsl: Path, workdir: Path, check: bool) -> int:
    """Each recipe.dsl: the recipe composed with its default style and decision model on CPU, in the Router's DSL.
    Levels have no DSL form, so the file shows the models the default style puts on them.
    """
    stale = []
    for rid in tree.routing:
        text = decompile(tree.compose(rid, platform="cpu"), workdir / rid, sr_dsl)
        path = tree.root / "routing" / rid / "recipe.dsl"
        if check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(str(path.relative_to(REPO)))
        else:
            path.write_text(text, encoding="utf-8")
    if stale:
        print(
            "stale recipe.dsl (run: python3 recipes/tools/build.py dsl):\n  "
            + "\n  ".join(stale),
            file=sys.stderr,
        )
        return 1
    return 0


def metadata(recipe: dict[str, Any], style: str) -> dict[str, Any]:
    return {
        "schema_version": "vllm-sr/recipe-metadata/v1",
        "id": f"{recipe['id']}-{style}",
        "name": f"{recipe['title']} ({style})",
        "version": recipe["version"],
        "description": recipe["summary"],
        "authors": recipe["authors"],
        "license": recipe["license"],
        "tags": recipe.get("tags", []),
        "links": {
            "source": f"https://github.com/vllm-project/semantic-router/tree/main/recipes/routing/{recipe['id']}"
        },
    }


def bundles(
    tree: compose.Recipes,
    out: Path,
    sr_dsl: Path,
    workdir: Path,
    decision_model: str | None,
    platform: str | None,
    all_styles: bool,
) -> int:
    """One five-file bundle per recipe and style, in the shape recipe conformance discovers, and their catalog.
    Each recipe composes with its probes' reader, the decision model and platform their expectations are written
    against, unless a decision model or platform is given. Conformance reads a bundle's assets by repository path, so
    the bundles live in the repository.
    """
    out = out.resolve()
    if not out.is_relative_to(REPO):
        raise compose.RecipeError(
            f"bundles go under the repository ({REPO}), not {out}"
        )
    catalog = [
        "# Recipe bundles",
        "",
        "Composed by `recipes/tools/build.py bundles`.",
        "",
    ]
    for rid, recipe in tree.routing.items():
        styles = (
            recipe["packs"]["supported"] if all_styles else [recipe["packs"]["default"]]
        )
        source = compose._load(tree.root / "routing" / rid / "probes.yaml")
        reader = source.pop("reader")
        model = decision_model or reader["decision_model"]
        where = platform or reader["platform"]
        for style in styles:
            name = f"{rid}-{style}"
            directory = out / name
            directory.mkdir(parents=True, exist_ok=True)
            config = tree.compose(rid, style, model, where)
            (directory / "config.yaml").write_text(
                compose.render(config), encoding="utf-8"
            )
            if style == recipe["packs"]["default"]:
                # The DSL holds no decision model or platform, so recipe.dsl (kept current by dsl --check) is this
                # composition's, and no sr-dsl is needed.
                (directory / "recipe.dsl").write_bytes(
                    (tree.root / "routing" / rid / "recipe.dsl").read_bytes()
                )
            else:
                (directory / "recipe.dsl").write_text(
                    decompile(config, workdir / name, sr_dsl), encoding="utf-8"
                )
            (directory / "metadata.yaml").write_text(
                compose.dump(metadata(recipe, style)), encoding="utf-8"
            )
            (directory / "README.md").write_bytes(
                (tree.root / "routing" / rid / "README.md").read_bytes()
            )
            relative = directory.relative_to(REPO).as_posix()
            probes = {
                **source,
                "name": name,
                "routing_assets": {
                    "yaml": f"{relative}/config.yaml",
                    "dsl": f"{relative}/recipe.dsl",
                },
            }
            (directory / "probes.yaml").write_text(
                compose.dump(probes), encoding="utf-8"
            )
            catalog.append(f"- [{name}]({name}/README.md)")
    (out / "README.md").write_text("\n".join(catalog) + "\n", encoding="utf-8")
    return 0


SUPPORT_MATRIX = (
    REPO / "website" / "docs" / "installation" / "_harness-support-matrix.md"
)
LEVEL_TITLES = {"supported": "Supported", "preview": "Preview", None: "Not listed"}


def support_matrix(tree: compose.Recipes) -> str:
    """The harness support table for the docs, from harnesses/*.yaml: each harness's level and its checks."""
    checks = tree.taxonomy["support_checks"]
    lines = [
        "{/* Generated by recipes/tools/build.py support-matrix from recipes/harnesses/*.yaml. Don't edit. */}",
        "",
        "| Harness | Level | " + " | ".join(c["title"] for c in checks) + " |",
        "| --- | --- | " + " | ".join("---" for _ in checks) + " |",
    ]
    for hid, harness in sorted(
        tree.harnesses.items(), key=lambda item: item[1]["title"]
    ):
        cells = []
        for check in checks:
            entry = harness["support"]["checks"][check["id"]]
            docs = (entry.get("evidence") or {}).get("docs")
            cells.append(
                {
                    "done": f"[done]({docs})" if docs else "done",
                    "open": "open",
                    "not-applicable": "n/a",
                }[entry["status"]]
            )
        lines.append(
            f"| {harness['title']} | {LEVEL_TITLES[tree.support_level(hid)]} | "
            + " | ".join(cells)
            + " |"
        )
    return "\n".join(lines) + "\n"


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return value


def record(
    tree: compose.Recipes, set_id: str, url: str, model: str, platform: str, day: str
) -> dict[str, Any]:
    """Ask a running Engine a judgment set's request and keep its answer as the set's sample."""
    path = tree.root / "judgments" / set_id / "judgment.yaml"
    if not path.is_file():
        raise compose.RecipeError(f"unknown judgment set {set_id!r}")
    doc = compose._load(path)
    body = json.dumps({"model": model, **doc["request"]}).encode("utf-8")
    request = urllib.request.Request(
        f"{url.rstrip('/')}/v1/systemone",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            answer = json.load(response)
    except urllib.error.HTTPError as error:
        raise compose.RecipeError(
            f"{set_id}: the Engine answered {error.code}: {error.read().decode('utf-8', 'replace')[:2000]}"
        ) from None
    sample = {
        "model": model,
        "platform": platform,
        "recorded": day,
        "answers": _rounded(answer["answers"]),
    }
    if answer.get("spans"):
        sample["spans"] = _rounded(answer["spans"])
    text = (
        path.read_text(encoding="utf-8").split("\nsample:\n", 1)[0].rstrip("\n") + "\n"
    )
    path.write_text(text + compose.dump({"sample": sample}), encoding="utf-8")
    return sample


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("schema")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("facts")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("index")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("dsl")
    p.add_argument("--check", action="store_true")
    p.add_argument("--sr-dsl", type=Path, default=SR_DSL)
    p.add_argument(
        "--work", type=Path, default=REPO / ".agent-harness" / "recipes" / "dsl"
    )
    p = sub.add_parser("bundles")
    p.add_argument(
        "--out", type=Path, default=REPO / ".agent-harness" / "recipes" / "bundles"
    )
    p.add_argument("--sr-dsl", type=Path, default=SR_DSL)
    p.add_argument(
        "--work",
        type=Path,
        default=REPO / ".agent-harness" / "recipes" / "bundles-work",
    )
    p.add_argument(
        "--decision-model", help="in place of each recipe's probe reader's model"
    )
    p.add_argument(
        "--platform", help="in place of each recipe's probe reader's platform"
    )
    p.add_argument(
        "--all-styles",
        action="store_true",
        help="every supported style, not only each recipe's default",
    )
    p = sub.add_parser("support-matrix", help="write the docs' harness support table")
    p.add_argument("--check", action="store_true")
    p = sub.add_parser(
        "record", help="record a judgment set's sample answer from a running Engine"
    )
    p.add_argument("set")
    p.add_argument(
        "--url",
        required=True,
        help="the Engine's base URL, such as http://127.0.0.1:8000",
    )
    p.add_argument("--model", required=True)
    p.add_argument("--platform", required=True)
    p.add_argument("--date", default=time.strftime("%Y-%m-%d"))
    args = parser.parse_args(argv)
    tree = compose.default()
    try:
        if args.command == "schema":
            args.out.mkdir(parents=True, exist_ok=True)
            for name, schema in schemas(tree).items():
                (args.out / f"{name}.json").write_text(
                    json.dumps(schema, indent=2) + "\n", encoding="utf-8"
                )
        elif args.command == "facts":
            args.out.write_text(
                json.dumps(facts(tree), indent=2) + "\n", encoding="utf-8"
            )
        elif args.command == "index":
            args.out.write_text(
                json.dumps(index(tree), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        elif args.command == "dsl":
            return dsl(tree, args.sr_dsl, args.work, args.check)
        elif args.command == "bundles":
            return bundles(
                tree,
                args.out,
                args.sr_dsl,
                args.work,
                args.decision_model,
                args.platform,
                args.all_styles,
            )
        elif args.command == "support-matrix":
            text = support_matrix(tree)
            if args.check:
                if (
                    not SUPPORT_MATRIX.is_file()
                    or SUPPORT_MATRIX.read_text(encoding="utf-8") != text
                ):
                    print(
                        "stale harness support table (run: python3 recipes/tools/build.py support-matrix)",
                        file=sys.stderr,
                    )
                    return 1
            else:
                SUPPORT_MATRIX.write_text(text, encoding="utf-8")
        elif args.command == "record":
            print(
                json.dumps(
                    record(
                        tree, args.set, args.url, args.model, args.platform, args.date
                    ),
                    indent=2,
                    ensure_ascii=False,
                )
            )
    except compose.RecipeError as error:
        print(f"build: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Check the recipes/ tree: schemas, references, composition, verification claims and leaks.

    python3 recipes/tools/check.py

Router validation of the composed configs (vllm-sr config validate) and the live probes run separately:
make recipes-validate, and recipe conformance on the bundles build.py writes.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import build  # noqa: E402
import compose  # noqa: E402

ROUTING_FILES = (
    "recipe.yaml",
    "recipe.dsl",
    "probes.yaml",
    "README.md",
    "CHANGELOG.md",
)
PLATFORM_CLASSES = {"cpu": "cpu", "amd": "rocm", "nvidia": "cuda"}
# What may never be published: IPv4 addresses but loopback and the wildcard, mail addresses outside the
# documentation domains (RFC 2606), and credentials.
LEAKS = {
    "address": re.compile(
        r"\b(?!127\.0\.0\.1\b|0\.0\.0\.0\b)(?:\d{1,3}\.){3}\d{1,3}\b"
    ),
    "mail": re.compile(
        r"\b[A-Za-z0-9._%+-]+@(?!example\.(?:com|org|net)\b)[A-Za-z0-9-]+\.[A-Za-z0-9.-]+\b"
    ),
    "credential": re.compile(
        r"\b(?:sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|xox[abprs]-[A-Za-z0-9-]{10,})"
    ),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}


def problems(tree: compose.Recipes) -> list[str]:
    out: list[str] = []
    out += _taxonomy(tree)
    out += _schemas(tree)
    out += _routing(tree)
    out += _styles(tree)
    out += _decision_models(tree)
    out += _answers(tree)
    out += _harnesses(tree)
    out += _compositions(tree)
    out += _leaks(tree.root)
    return out


def _taxonomy(tree: compose.Recipes) -> list[str]:
    """Each vocabulary entry is an id with a title; an unquoted comma in a flow mapping would split it in two."""
    out = []
    for section in (
        "levels",
        "categories",
        "scenarios",
        "deployments",
        "decision_model_families",
        "platforms",
    ):
        ids = []
        for entry in tree.taxonomy.get(section) or []:
            if (
                not isinstance(entry.get("id"), str)
                or not isinstance(entry.get("title"), str)
                or None in entry.values()
            ):
                out.append(f"taxonomy.yaml: {section}: malformed entry {entry}")
            ids.append(entry.get("id"))
        if len(ids) != len(set(ids)):
            out.append(f"taxonomy.yaml: {section}: duplicate ids")
    new = tree.taxonomy.get("new_models") or []
    if len(new) != len(set(new)):
        out.append("taxonomy.yaml: new_models: duplicate ids")
    out += [
        f"taxonomy.yaml: new_models: no decision model {slug!r}"
        for slug in new
        if slug not in tree.decision_models
    ]
    out += [
        f"taxonomy.yaml: new_models: {slug} has no meta.{key}, which its card shows"
        for slug in new
        if slug in tree.decision_models
        for key in ("tagline", "size")
        if not tree.decision_models[slug]["meta"].get(key)
    ]
    return out


def _schemas(tree: compose.Recipes) -> list[str]:
    out = []
    schema = build.schemas(tree)
    layers = {
        "routing-recipe": sorted((tree.root / "routing").glob("*/recipe.yaml")),
        "model-pack": sorted((tree.root / "packs").glob("*.yaml")),
        "decision-model": sorted((tree.root / "decision-models").glob("*/*.yaml")),
        "harness": sorted((tree.root / "harnesses").glob("*.yaml")),
    }
    for layer, paths in layers.items():
        validator = Draft202012Validator(schema[layer])
        for path in paths:
            for error in sorted(
                validator.iter_errors(compose._load(path)),
                key=lambda e: list(e.absolute_path),
            ):
                where = "/".join(str(p) for p in error.absolute_path) or "<root>"
                out.append(f"{path.relative_to(tree.root)}: {where}: {error.message}")
    return out


def _routing(tree: compose.Recipes) -> list[str]:
    out = []
    levels = [level["id"] for level in tree.taxonomy["levels"]]
    for directory in sorted((tree.root / "routing").iterdir()):
        if not directory.is_dir():
            continue
        missing = [f for f in ROUTING_FILES if not (directory / f).is_file()]
        if missing:
            out.append(f"routing/{directory.name}: missing {', '.join(missing)}")
    claimed: dict[str, str] = {}
    for rid, recipe in tree.routing.items():
        for old in recipe.get("previous_ids") or []:
            if old in tree.routing:
                out.append(
                    f"routing/{rid}: previous id {old!r} is a current recipe's id"
                )
            elif old in claimed:
                out.append(
                    f"routing/{rid}: previous id {old!r} is also {claimed[old]}'s"
                )
            claimed[old] = rid
    for rid, recipe in tree.routing.items():
        where = f"routing/{rid}"
        if (tree.root / "routing" / rid / "recipe.yaml").is_file() is False or recipe[
            "recipe"
        ]["name"] != rid:
            out.append(f"{where}: the directory, id and recipe.name must agree")
        for style in [recipe["packs"]["default"], *recipe["packs"]["supported"]]:
            if style not in tree.styles:
                out.append(f"{where}: unknown style {style!r}")
        if recipe["packs"]["default"] not in recipe["packs"]["supported"]:
            out.append(f"{where}: its default style must be supported")
        dm = recipe["decision_model"]
        defaults = dm["default"] if isinstance(dm["default"], dict) else {}
        for key, model in defaults.items():
            try:
                serving = tree.decision_model(model).get("serving") or {}
            except compose.RecipeError as error:
                out.append(f"{where}: {error}")
                continue
            platforms = compose.GPU_PLATFORMS if key == "gpu" else (key,)
            missing = [p for p in platforms if p not in serving]
            if missing:
                out.append(
                    f"{where}: its {key} default {model} has no serving entry for {', '.join(missing)}"
                )
        used = {compose.parse_slot(step["model"])[0] for step in recipe["ladder"]}
        if used - set(recipe["levels"]):
            out.append(
                f"{where}: its ladder uses levels it doesn't list: {sorted(used - set(recipe['levels']))}"
            )
        decisions = [d["name"] for d in recipe["recipe"]["decisions"]]
        if set(decisions) != set(recipe["bindings"]):
            out.append(
                f"{where}: bindings must name every decision once: missing {sorted(set(decisions) - set(recipe['bindings']))}, "
                f"extra {sorted(set(recipe['bindings']) - set(decisions))}"
            )
        for name, binding in recipe["bindings"].items():
            if binding.get("start") and binding["start"] not in levels:
                out.append(
                    f"{where}: binding {name} starts on unknown level {binding['start']!r}"
                )
        probes = (
            compose._load(tree.root / "routing" / rid / "probes.yaml")
            if (tree.root / "routing" / rid / "probes.yaml").is_file()
            else {}
        )
        probed = {
            group.get("expected_decision") for group in probes.get("decisions") or []
        }
        if probes and set(decisions) - probed:
            out.append(f"{where}: no probe reaches {sorted(set(decisions) - probed)}")
        if probes:
            out += _reader(tree, f"{where}/probes.yaml", probes.get("reader"))
        changelog = build._changelog(tree.root / "routing" / rid / "CHANGELOG.md")
        if (
            not changelog
            or changelog[0]["version"] != recipe["version"]
            or changelog[0]["date"] != recipe["date_updated"]
        ):
            out.append(
                f"{where}: CHANGELOG.md must open with '## {recipe['version']} - {recipe['date_updated']}'"
            )
    return out


def _reader(tree: compose.Recipes, where: str, reader: object) -> list[str]:
    """A probe set's reader: the decision model and platform its expectations are written against, which CI runs it
    with."""
    if not isinstance(reader, dict) or set(reader) != {"decision_model", "platform"}:
        return [f"{where}: reader must name a decision_model and a platform"]
    try:
        serving = tree.decision_model(reader["decision_model"]).get("serving") or {}
    except compose.RecipeError as error:
        return [f"{where}: reader: {error}"]
    if reader["platform"] not in serving:
        return [
            f"{where}: its reader {reader['decision_model']} has no serving entry for {reader['platform']}"
        ]
    return []


def _styles(tree: compose.Recipes) -> list[str]:
    out = []
    claimed: dict[str, str] = {}
    for sid, style in tree.styles.items():
        for old in style.get("previous_ids") or []:
            if old in tree.styles:
                out.append(f"packs/{sid}: previous id {old!r} is a current style's id")
            elif old in claimed:
                out.append(f"packs/{sid}: previous id {old!r} is also {claimed[old]}'s")
            claimed[old] = sid
    for sid, style in tree.styles.items():
        where = f"packs/{sid}"
        named = {m for ids in (style.get("levels") or {}).values() for m in ids}
        named |= {m for ids in (style.get("pools") or {}).values() for m in ids}
        for adjust in (style.get("recipes") or {}).values():
            named |= {
                m
                for part in ("levels", "pools")
                for ids in (adjust.get(part) or {}).values()
                for m in ids
            }
        for model in sorted(named - set(style.get("models") or {})):
            out.append(f"{where}: {model} has no entry under models")
        for model, spec in (style.get("models") or {}).items():
            if model not in tree.catalog.models:
                out.append(f"{where}: {model} has no card in config/catalog")
            if spec["provider"] not in (style.get("providers") or {}):
                out.append(
                    f"{where}: {model}'s provider {spec['provider']!r} is not under providers"
                )
            if spec["provider"] == "vllm" and not (
                spec.get("port") and spec.get("hf_id")
            ):
                out.append(
                    f"{where}: {model} is served by vLLM, so it needs hf_id and port"
                )
        for rid in style.get("recipes") or {}:
            if rid not in tree.routing:
                out.append(f"{where}: adjusts unknown recipe {rid!r}")
    return out


def _answers(tree: compose.Recipes) -> list[str]:
    """A recipe's default decision models answer every question type its signals ask."""
    out = []
    runtime = build.catalog()
    for rid, recipe in tree.routing.items():
        asked = set(compose.question_types(recipe))
        for model in dict.fromkeys(recipe["decision_model"]["default"].values()):
            known = runtime.get(model)
            if known and asked - set(known.question_types):
                out.append(
                    f"routing/{rid}: its default {model} doesn't answer {', '.join(sorted(asked - set(known.question_types)))}"
                )
    return out


def _formats(tree: compose.Recipes) -> list[str]:
    """One file for a model: each of its formats is a variant there, once, by the model id the runtime's catalog has for
    it, and none has a file of its own."""
    out = []
    runtime = build.catalog()
    owners: dict[str, str] = {}
    for slug, doc in tree.decision_models.items():
        where = f"decision-models/{doc['provider']['id']}/{slug}"
        seen: dict[str, str] = {}
        for name, model_id in compose.variant_ids(doc).items():
            precision = doc["variants"][name]["precision"]
            if precision in seen:
                out.append(
                    f"{where}: {precision} is both its {seen[precision]} and its {name} variant"
                )
            seen.setdefault(precision, name)
            model = runtime.get(model_id)
            if model is None:
                out.append(
                    f"{where}: its {name} variant {model_id} is not in the runtime catalog"
                )
                continue
            if name == "default":
                if model.quantized:
                    out.append(
                        f"{where}: {model_id} is a format of another model: list it under that model's variants"
                    )
                continue
            if model.quantized and model.quantized.lower() != precision:
                out.append(
                    f"{where}: its {name} variant {model_id} is {model.quantized} in the runtime catalog, not {precision}"
                )
            if model_id.split("/", 1)[0] != doc["provider"]["id"]:
                out.append(
                    f"{where}: its {name} variant {model_id} is not under its provider's org"
                )
            if model_id in owners:
                out.append(f"{where}: {model_id} is also {owners[model_id]}'s variant")
            owners.setdefault(model_id, where)
    return out


def _decision_models(tree: compose.Recipes) -> list[str]:
    """A verified platform has the runtime's reference answers for its device class, and each hardware it claims (its
    validated_on, else every hardware of the platform) is listed by a record of a run of the model on that
    hardware."""
    out = _decision_model_providers(tree)
    formats = _formats(tree)
    if formats:  # without them the catalog's facts can't be read
        return out + formats
    runtime = build.facts(tree)
    hardware = tree.taxonomy["hardware"]
    for slug, doc in tree.decision_models.items():
        where = f"decision-models/{doc['provider']['id']}/{slug}"
        references = set(runtime[slug]["reference_device_classes"])
        records = doc.get("records") or []
        for platform, status in doc["meta"]["hardware"].items():
            if status != "verified":
                continue
            if PLATFORM_CLASSES[platform] not in references:
                out.append(
                    f"{where}: {platform} is marked verified, but the runtime has no reference answers for it"
                )
            claimed = (doc["serving"].get(platform) or {}).get("validated_on") or [
                hw for hw, spec in hardware.items() if spec["platform"] == platform
            ]
            for hw in claimed:
                if not any(
                    platform in (r.get("platforms") or [])
                    and hw in (r.get("hardware") or [])
                    for r in records
                ):
                    out.append(
                        f"{where}: {platform} claims {hw} verified, but no record of a run on it is listed"
                    )
        for platform, serving in doc["serving"].items():
            for hw in serving.get("validated_on") or []:
                if hardware[hw]["platform"] != platform:
                    out.append(f"{where}: {hw} is not {platform} hardware")
            if (
                serving.get("validated_on")
                and doc["meta"]["hardware"].get(platform) != "verified"
            ):
                out.append(
                    f"{where}: {platform} names validated hardware but isn't verified"
                )
        for record in records:
            source = build.REPO / record["source"]
            if not source.is_file():
                out.append(f"{where}: record {record['source']} doesn't exist")
                continue
            text = source.read_text(encoding="utf-8", errors="replace")
            if not _names(text, slug):
                out.append(f"{where}: record {record['source']} doesn't name {slug}")
            for hw in record.get("hardware") or []:
                platform = (hardware.get(hw) or {}).get("platform")
                if platform not in (record.get("platforms") or []):
                    out.append(
                        f"{where}: record {record['source']} names {hw} but not its platform"
                    )
                if not _names_hardware(text, hardware.get(hw) or {}):
                    out.append(
                        f"{where}: record {record['source']} lists {hw}, but its text doesn't name it"
                    )
            for name in record.get("variants") or []:
                variant = doc["variants"].get(name)
                if variant is None:
                    out.append(
                        f"{where}: record {record['source']} lists {name}, which is none of its variants"
                    )
                elif not build.names_format(text, variant["precision"]):
                    out.append(
                        f"{where}: record {record['source']} lists {name}, but its text doesn't name {variant['precision']}"
                    )
    return out


def _names(text: str, slug: str) -> bool:
    """Whether a record names a model by its slug, not only inside a longer name (d3 inside d3-mini or d3.1-nano)."""
    return (
        re.search(rf"(?<![\w.-]){re.escape(slug)}(?![\w-]|\.\d)", text, re.I)
        is not None
    )


def _names_hardware(text: str, spec: dict) -> bool:
    if spec.get("platform") == "cpu":
        return re.search(r"\bCPUs?\b", text) is not None
    name = spec.get("display_name", "")
    return bool(name) and re.search(re.escape(name), text, re.I) is not None


def _decision_model_providers(tree: compose.Recipes) -> list[str]:
    """decision-models/<provider>/<slug>.yaml: the provider is the org that publishes the model, its block is the same
    in all of its files, and a slug names one model across providers."""
    out = []
    families = {f["id"]: f for f in tree.taxonomy["decision_model_families"]}
    blocks: dict[str, dict] = {}
    slugs: dict[str, str] = {}
    for path in sorted((tree.root / "decision-models").glob("*/*.yaml")):
        doc = compose._load(path)
        where = path.relative_to(tree.root).with_suffix("").as_posix()
        provider, pid = doc.get("provider") or {}, path.parent.name
        meta, model = doc.get("meta") or {}, doc.get("model") or {}
        if provider.get("id") != pid:
            out.append(f"{where}: provider.id must be its directory, {pid!r}")
        if str(model.get("model_id", "")).split("/", 1)[0] != pid:
            out.append(
                f"{where}: its model_id must be under its provider's org, {pid}/"
            )
        if meta.get("slug") != path.stem:
            out.append(f"{where}: the file must be named by meta.slug")
        if meta.get("provider") != provider.get("name"):
            out.append(f"{where}: meta.provider must be provider.name")
        if blocks.setdefault(pid, provider) != provider:
            out.append(
                f"{where}: its provider block differs from another {pid} model's"
            )
        if meta.get("slug") in slugs:
            out.append(
                f"{where}: slug {meta['slug']!r} is also {slugs[meta['slug']]}'s"
            )
        slugs.setdefault(meta.get("slug"), where)
        family = families.get(model.get("family"))
        if family and family["provider"] != pid:
            out.append(
                f"{where}: family {family['id']} belongs to {family['provider']}"
            )
        logo = provider.get("logo")
        if logo and not (build.REPO / logo).is_file():
            out.append(f"{where}: provider logo {logo} doesn't exist")
    return out


def _harnesses(tree: compose.Recipes) -> list[str]:
    out = []
    for hid, harness in tree.harnesses.items():
        if not harness.get("connect") and not harness.get("manual"):
            out.append(f"harnesses/{hid}: needs connect or manual")
        for check, entry in (
            (harness.get("support") or {}).get("checks") or {}
        ).items():
            where = f"harnesses/{hid}: support check {check}"
            evidence = entry.get("evidence") or {}
            if entry.get("status") == "done":
                missing = [
                    k for k in ("test", "docs", "versions") if not evidence.get(k)
                ]
                if missing:
                    out.append(
                        f"{where} is done without evidence: {', '.join(missing)}"
                    )
            elif entry.get("status") == "not-applicable" and not entry.get("note"):
                out.append(f"{where} is not applicable without a note saying why")
    return out


def evidence_problems(tree: compose.Recipes) -> list[str]:
    """Whether the evidence of each done check exists in this tree: the test's file, and the docs page its link names.
    The evidence comes from several branches, so this runs once they are together."""
    out = []
    docs = compose.RECIPES_ROOT.parent / "website" / "docs"
    for hid, harness in tree.harnesses.items():
        for check, entry in (
            (harness.get("support") or {}).get("checks") or {}
        ).items():
            evidence = entry.get("evidence") or {}
            if entry.get("status") != "done":
                continue
            test = str(evidence.get("test", "")).split("::", 1)[0]
            if test and not (compose.RECIPES_ROOT.parent / test).is_file():
                out.append(
                    f"harnesses/{hid}: support check {check}: no test file {test}"
                )
            page = re.match(
                r"^https://vllm-sr\.ai/docs/([^#?]+)", str(evidence.get("docs", ""))
            )
            if page and not any(
                (docs / f"{page.group(1).rstrip('/')}{ext}").is_file()
                for ext in (".md", ".mdx")
            ):
                out.append(
                    f"harnesses/{hid}: support check {check}: no docs page {page.group(1)}"
                )
    return out


def _compositions(tree: compose.Recipes) -> list[str]:
    out = []
    for rid, sid in compose.combinations(tree):
        try:
            config = tree.compose(rid, sid)
        except compose.RecipeError as error:
            out.append(f"compose {rid} --style {sid}: {error}")
            continue
        for decision in config["recipes"][0]["decisions"]:
            if not decision.get("modelRefs"):
                out.append(
                    f"compose {rid} --style {sid}: decision {decision['name']} got no models"
                )
    return out


def _leaks(root: Path) -> list[str]:
    out = []
    for path in sorted(root.rglob("*")):
        if (
            not path.is_file()
            or "site" in path.relative_to(root).parts[:1]
            or path.suffix not in {".yaml", ".md", ".py", ".dsl", ".json"}
        ):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for kind, pattern in LEAKS.items():
            for match in pattern.finditer(text):
                out.append(
                    f"{path.relative_to(root)}: a {kind} ({match.group(0)[:4]}...)"
                )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--evidence",
        action="store_true",
        help="also check that every done check's test and docs page exist",
    )
    args = parser.parse_args()
    tree = compose.default()
    found = problems(tree) + (evidence_problems(tree) if args.evidence else [])
    for problem in found:
        print(problem, file=sys.stderr)
    if found:
        print(f"recipes check: {len(found)} problem(s)", file=sys.stderr)
        return 1
    print("recipes check: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
